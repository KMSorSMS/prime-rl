/* Structured 5-block Chinese RL Metric Dictionary for Prime-RL Dashboard.
 * Covers BOTH the Overview tab and all 144+ keys in the Metrics tab via a
 * 3-tier lookup:
 *   Tier 1: Exact rich 5-block entries & alias redirects (zero duplication)
 *   Tier 2: Dedicated entries for standalone secondary metrics
 *   Tier 3: Smart pattern/suffix composers (quantiles, ratios, profiler spans)
 *
 * Every entry returns:
 *   { label, terms, plain, formula, trend, caveat, action, agent }
 * Formulas use clean Unicode + monospace code style (never raw LaTeX $...$).
 */
(function () {
  const ENTRIES = {
    // =========================================================================
    // 1. Stability & Mismatch / IS (训推一致性、重要性采样尾部与策略漂移)
    // =========================================================================
    "mismatch_kl/all/mean": {
      label: "train–infer KL",
      terms: "train–infer = 训练端(Megatron) vs 推理端(SGLang)；KL = 两个概率分布的差异度；all = 含全部微步(substep)",
      plain: "衡量同一批回答在“推理生成时”和“训练反传时”两套概率分布的总体偏离度。",
      formula: "Δ_i = clamp(ln p_train(a_i) − ln p_sample(a_i), −20, 20)\nr_i = exp(Δ_i) = p_train / p_sample\nKL_k3 = mean(r_i − 1 − Δ_i) ≥ 0",
      trend: "采用业界标配 Schulman k3 非负算法（不会正负抵消）。当 num_substeps > 1 时，从第 1 个微步起模型参数已更新，这里混合了“引擎误差 + 本步更新步幅”。正常 < 0.01。",
      action: "① 若偏高但 engine KL (substep 0) 很低 → 只是单步步幅大，调小 lr 或 num_substeps；② 若两者都高 → 排查权重同步或模板对齐 Bug。",
    },
    "mismatch_kl/tim_substep0": {
      label: "engine KL (substep 0)",
      terms: "TIM = Train-Inference Mismatch（训推不一致）；substep 0 = 第 1 份数据（权重尚未更新、两端参数理论上完全一致）",
      plain: "RL 防崩溃第一生命线：剔除策略更新干扰后，纯粹测推理引擎和训练引擎对同一份权重算出的概率差有多大。",
      formula: "仅取 substep == 0 的回复词：\nTIM_0 = mean(r_i − 1 − Δ_i) ≥ 0\n（仅 num_substeps > 1 时单独上报）",
      trend: "半精度（BF16/FP16）下正常应在 1e-4 ~ 5e-3 之间平稳波动（理想接近 0）。",
      action: "≥ 0.02 几乎必是工程 Bug：① 查权重同步是否漏层/错位；② 查对话模板（Chat Template）、位置编码（RoPE）与量化开关（FP8/INT8）两端是否一致；③ 查注意力后端设置。",
    },
    "kl_ent_ratio/mean": {
      label: "KL / entropy ratio",
      terms: "KL = 训推 k3 KL 散度；entropy = 策略熵（模型写词时的犹豫/探索空间）；ratio = 比值",
      plain: "偏移信噪比：把训推偏差除以模型自身的随机性。同样 0.01 的 KL，在熵为 1.0 时不痛不痒，在熵只剩 0.05 的后期杀伤力巨大。",
      formula: "kl_ent_ratio = mismatch_kl/all/mean ÷ (max(H(π), 0) + 1e-8)\n（无全词表熵时以 sample_nll 替代 H(π)）",
      trend: "后期随着策略熵自然变小，即使绝对 KL 不变，比值也会略微抬升；健康范围 < 0.05。",
      action: "≥ 0.15 说明训推噪声已占策略不确定性的很大比例，易带偏后期收敛，需收紧权重同步或降低 lr。",
    },
    "optim/kl_sample_train_v1": {
      label: "KL first-order (v1)",
      terms: "kl_sample_train = 采样相对训练的 KL；v1 = 一阶有符号均值估计（k1）",
      plain: "采样端与训练端对数概率的直接平均差，数值上正好等于 train_nll − sample_nll。",
      formula: "KL_v1 = mean(ln p_sample(a_i) − ln p_train(a_i))\n      = train_nll − sample_nll（未截断）",
      trend: "v1 有正负号，一高一低可能互相抵消；建议搭配非负的 v2（平方）与 k3 一起看。",
      action: "长期明显偏离 0（持续正或负）说明存在系统性置信度/温度偏差。",
    },
    "optim/kl_sample_train_v2": {
      label: "KL quadratic (v2)",
      terms: "quadratic = 二次平方；v2 = 二阶非负 KL 估计量（k2）",
      plain: "用对数概率差的“平方均值”衡量训推偏离——就算一半词偏高、一半词偏低，平方后也不会互相抵消把问题藏起来。",
      formula: "KL_v2 = 0.5 × mean((ln p_sample(a_i) − ln p_train(a_i))²) ≥ 0",
      trend: "小偏差时 KL_v2 ≈ KL_k3；若 v2 明显大于 v1，说明存在剧烈的双向波动。",
      action: "持续 ≥ 0.05 时依次检查权重同步、数值精度（BF16）与单步学习率。",
    },
    "is/token_mult_prob_error": {
      label: "token prob error",
      terms: "is/ = Importance Sampling（重要性采样，按 r = 训练概率/推理概率 给样本纠偏）；mult = 乘法倍数；prob error = 概率误差",
      plain: "平均而言，推理端和训练端对同一个词算出的概率“差了几倍”（无论谁大谁小都按 ≥ 1 的倍数算）。",
      formula: "mult_prob_error = mean(exp(min(|Δ_i|, 20)))\n                = mean(max(p_train/p_sample, p_sample/p_train))",
      trend: "理想紧贴 1.0（如 1.005 ~ 1.02，平均误差 < 2%）。",
      caveat: "因含 exp(|Δ|)，全批 35 万词里只要出现 1 颗 |Δ| ≥ 20 的负尾离群词，均值就能被单点拉爆到 ~1385！遇到孤立毛刺先查相邻「log-prob gap tail」卡片的 p99（is/log_ratio_abs_p99）和「effective sample size」卡片（is/ess_ratio），别慌。",
      action: "若连续多步 ≥ 1.05 且「log-prob gap tail」卡片的 p99 同步抬升，说明整体训推偏差过大，查权重同步或降 lr。",
    },
    "is/log_ratio_abs_max": {
      label: "log-prob gap tail",
      terms: "log-prob = 对数概率(ln p)；gap = 训推差距；tail = 长尾极值；is/ = 重要性采样；abs = 绝对值；max / p99 = 最大值 / 99% 分位数",
      plain: "对比同一批回答在“推理采样”与“训练反传”时算出的用词概率差距。p99 看 99% 词的整体对齐度，max 专盯全批几十万词里偏差最极端的那 1 颗词。",
      formula: "Δ_i = ln p_train(a_i) − ln p_sample(a_i)（未截断）\nmax = max(|Δ_i|)，  p99 = quantile_0.99(|Δ_i|)\n倍数换算 = exp(|Δ|)：0.18≈1.2倍 · 0.3≈1.35倍 · 2.5≈12倍 · 5≈148倍",
      trend: "开 num_substeps ≥ 2 时，单步偶发 max 跳到 10~20+ 常来自单条轨迹里的 1 颗负尾词（p_train ≪ p_sample，比值≈0），会被 PPO 下界自动挡住；真正危险的是正尾（p_train ≫ p_sample）或 p99 整体抬高。",
      caveat: "几十万词里单点负尾毛刺很常见：只要本图 p99 < 0.3 且相邻「effective sample size」卡片（is/ess_ratio）> 0.7，偶发高 max 通常无碍。",
      action: "若 p99 ≥ 0.3 持续升高，或高 max 伴随 is/ratio_max 飙升：① 查权重同步与模板；② 开启 MIS（屏蔽异常句）/ TIS（封顶纠偏倍数）；③ 减小 lr 或 num_substeps。",
    },
    "is/log_ratio_abs_p99": { alias: "is/log_ratio_abs_max" },
    "is/ess_ratio": {
      label: "effective sample size",
      terms: "ESS = Effective Sample Size（有效样本量，按 action token 粒度计算）；ratio = 占全部 action token 总数 N 的比例；is/ = 重要性采样",
      plain: "在 token 粒度上衡量本步所有 action token 的纠偏权重 r_i 分布得均不均匀：所有词的 r_i 都接近 1.0 时，每个词平等贡献梯度，比值 ≈ 1.0；一旦有极少数词的 r_i 很大，分母里的 ∑ r_i² 会因平方被急剧撑爆、把比值压得很低，说明梯度被极少数大权重词垄断、真正有效参与估计的 token 很少。",
      formula: "ESS_ratio = (∑ r_i)² ÷ (N × ∑ r_i²) ∈ (0, 1]\n• N = 本步参与算梯度的 action token 总数，r_i = p_train / p_sample = exp(clamp(Δ_i, −20, 20))\n• 例（N=4）：权重 [1, 1, 1, 1] → 1.00；权重 [100, 1, 1, 1] → 0.265（有效 token 仅约 1.06 个）",
      trend: "所有 r_i ≈ 1 时等于 1.0；同步 RL 健康值常 > 0.90（底线 > 0.70）。",
      caveat: "负尾离群词（Δ_i ≪ 0）的 r_i ≈ 0，不会撑爆分母；只有正尾大权重词（Δ_i ≫ 0，r_i ≫ 1）才会把 ESS_ratio 拽低。",
      action: "跌破 0.5（尤其 ≤ 0.3）说明梯度被极少数大权重词垄断、方差极大，需降 lr、降异步滞后或开启 MIS/TIS 截断。",
    },
    "is/kl_k3_over_k2": {
      label: "KL tail skew (k3/k2)",
      terms: "tail skew = 长尾偏斜方向；k3 / k2 = 两种非负 KL 估计量（k3 对正向大偏差呈指数放大，k2 对正负偏差二次对称）",
      plain: "正负极端长尾方向探测器：小偏差时 k3 与 k2 近似相等（比值 ≈ 1.0）；出现离群词时可区分偏差主要在正尾（p_train ≫ p_sample）还是负尾（p_train ≪ p_sample）。",
      formula: "k3 = mean(r_i − 1 − Δ_i),  k2 = 0.5 × mean(Δ_i²)\nk3/k2 = (k3 + 1e-8) ÷ (k2 + 1e-8)（完全一致 k3 = k2 = 0 时精确等于 1.0）\n• > 2.0：正尾重尾（训练概率 ≫ 推理概率，最危险）\n• < 0.5：负尾重尾（训练概率 ≪ 推理概率，常被 PPO 下界挡住）",
      trend: "健康运行紧贴 1.0（正常区间 0.5 ~ 2.0）。",
      action: "持续 > 2.0 立刻联查「extreme-ratio seqs」卡片的 high（is/pos_extreme_seq_frac）与 Metrics 页的 is/ratio_max，并开启 MIS/TIS 防止梯度爆炸；偶发 < 0.5 且「effective sample size」卡片（is/ess_ratio）正常通常无害。",
    },
    "is/ppl_ratio": {
      label: "PPL ratio (train/smpl)",
      terms: "PPL = Perplexity（困惑度：写下个词平均在几个候选中犹豫）；train/smpl = 训练端除以采样端(sample)",
      plain: "看训练端和推理端谁更“自信/困惑”——专门抓系统性整体偏移（如温度设错、KV-Cache 或 RoPE 精度漂移）。",
      formula: "ppl_ratio = PPL_train ÷ PPL_sample\n          = exp(train_nll − sample_nll) = exp(−mean(Δ_i))",
      trend: "理想严格围绕 1.0 波动（健康 0.98 ~ 1.02）。比值 > 1 表示训练端比推理端更困惑。",
      action: "若长期稳定偏离 1.0（如一直停在 1.06 或 0.94），多为配置不一致：检查采样温度/top-p、权重导出精度或 KV-Cache 实现。",
    },
    "is/chi2_token": {
      label: "IS weight variance (χ²)",
      terms: "IS weight = 纠偏倍数 r；chi2 = χ²（Pearson 卡方散度的纯字母拼写）；token = 逐词级；seq = 整条序列连乘概率比（∑ Δ_{j,t}）",
      plain: "直接测重要性采样给梯度带来的额外波动方差——也就是纠偏倍数偏离理想值 1.0 的平均平方，越接近 0 梯度越稳。",
      formula: "χ²_token = mean((r_i − 1)²)\nχ²_seq   = mean((s_j − 1)²),  s_j = exp(clamp(∑_{t∈j} Δ_{j,t}, −20, 20))",
      trend: "同策略（on-policy，刚采完立刻训）常在 1e-4 ~ 1e-2；健康要求 token < 0.5、seq < 2.0。",
      action: "持续飙升说明拿过旧数据练新模型（off-policy 过重），需降 lr、减 num_substeps 或压低异步陈旧度。",
    },
    "is/chi2_seq": { alias: "is/chi2_token" },
    "is/veto_seq_frac": {
      label: "extreme-ratio seqs",
      terms: "veto (low) = 单侧负尾极端轨迹占比（ρ < 1e-4，Δ < −ln 10,000）；pos_extreme (high) = 单侧正尾极端轨迹占比（ρ > 1e4，Δ > +ln 10,000）",
      plain: "按正负方向拆开统计全批包含极端概率倍数的轨迹占比：low (veto_seq_frac) 监测训练概率比采样概率低超 10,000 倍的负尾轨迹，high (pos_extreme_seq_frac) 监测训练概率比采样概率高超 10,000 倍的正尾爆炸轨迹。",
      formula: "Δ_i = ln p_train(a_i) − ln p_sample(a_i)，ln(10,000) ≈ 9.2103\n• low (is/veto_seq_frac)        = 占比(单条回复内 min Δ_i < −ln 10,000，即 ρ < 1e-4)\n• high (is/pos_extreme_seq_frac) = 占比(单条回复内 max Δ_i > +ln 10,000，即 ρ > 1e4)",
      trend: "理想两条曲线都严格为 0。负尾偶发 1 条（如 1/128 ≈ 0.0078）时 r ≈ 0 通常被 PPO 下界截住；正尾一旦 > 0 会直接放大重要性采样权重，风险远高于负尾。",
      action: "若 high > 0 或 low 持续 ≥ 0.5%，排查权重同步/模板对齐，并开启序列级 MIS/TIS 屏蔽极端轨迹。",
    },
    "is/pos_extreme_seq_frac": {
      label: "pos extreme-ratio seqs",
      terms: "pos_extreme = 单侧正尾极端概率倍数（ρ = p_train / p_sample > 1e4）；seq_frac = 命中轨迹占比",
      plain: "全批回答里，包含至少 1 颗正尾极端放大词（训练概率比采样概率高超 10,000 倍）的轨迹占比。与负尾 veto（ρ < 1e-4）不同，正尾词会直接把重要性采样权重和梯度方差拉爆。",
      formula: "pos_extreme_seq_frac = 占比(单条回复内 max Δ_i > +ln(10,000) ≈ +9.21，即 ρ > 1e4)",
      trend: "理想严格为 0（警惕 ≥ 0.5%，告警 ≥ 2%）。",
      action: "一旦持续 > 0，立刻联查 is/ratio_max、is/ess_ratio 与权重同步/模板一致性，并开启 MIS/TIS 截断以防梯度爆炸。",
    },
    "optim/kl_pre_post_v1": {
      label: "step policy shift (KL)",
      terms: "pre_post = 本步更新前(pre)与更新后(post)；policy shift = 策略位移；v1/v2 = 一阶/二阶 KL",
      plain: "这一步优化器踩下去，到底把模型改了多大？用同一个推理引擎对比更新前后的真实变化，不受训推差异干扰。",
      formula: "v1 = mean(ln p_pre − ln p_post)\nv2 = 0.5 × mean((ln p_pre − ln p_post)²)",
      trend: "平稳小幅（v2 < 0.02）说明单步更新节奏温和可控。",
      action: "v2 ≥ 0.05 说明一步迈子太大、策略剧烈抖动，应调小 lr 或收紧梯度裁剪上限（grad_clip_norm）。",
    },
    "optim/kl_pre_post_v2": { alias: "optim/kl_pre_post_v1" },
    "kl_pre_post_v1": { alias: "optim/kl_pre_post_v1" },
    "kl_pre_post_v2": { alias: "optim/kl_pre_post_v1" },
    "kl_policy_base": {
      label: "policy vs base KL",
      terms: "policy = 当前训练中的采样策略；base = 原始底座模型；k1 / k2 / k3 = 一阶/二阶/非负 KL 估计",
      plain: "跑了这么多步之后，现在的模型离最初的底座模型已经漂出多远了（纯监控模式下不改梯度）。",
      formula: "d_i = ln p_sample(a_i) − ln p_base(a_i)\nk1 = mean(d_i),  k2 = 0.5 × mean(d_i²)\nk3 = mean(exp(clamp(−d_i, −20, 20)) − 1 − clamp(−d_i, −20, 20)) ≥ 0\nk3/k2 = (k3 + 1e-8) ÷ (k2 + 1e-8)",
      trend: "随训练自然缓慢爬升；长训一般期望 k3 < 0.2 ~ 0.5。",
      action: "若 k3 飙升失控，易伴随语言风格异化或通用能力遗忘，可加小系数 kl_penalty_coef（防跑偏惩罚绳）或回退早期存档点。",
    },
    "kl_policy_base_k2": { alias: "kl_policy_base" },
    "kl_policy_base_k3": { alias: "kl_policy_base" },
    "kl_policy_base_k3_over_k2": { alias: "kl_policy_base" },

    // =========================================================================
    // 2. Policy & Entropy (优势分布、有效梯度、80/20 分叉熵与 PPO/GSPO 裁剪)
    // =========================================================================
    "loss/sum": {
      label: "policy loss (sum)",
      terms: "policy loss = 策略梯度损失；sum = 全批所有词直接求和（未除以词数）",
      plain: "反向传播实际优化的目标总值（支持 PPO / CISPO / IS / DRO 等损失）。",
      formula: "PPO 示例：L_sum = −∑ min(r_i·A_i, clip(r_i, c_low, c_high)·A_i)\n（全批跨所有 substep 累加）",
      trend: "RL 每步拿刚采的新回答算正负优势（均值约 0），所以 loss 正常就在 0 附近晃、可正可负，且大小随 batch 词数波动。",
      caveat: "千万别拿预训练/SFT 的眼光盼 RL loss 单调下降！不降甚至为正都完全正常。",
      action: "只盯两件事：是否出现 NaN/Inf，或突然跳变几个数量级。",
    },
    "loss/per_action_token": {
      label: "loss / action token",
      terms: "action token = 模型自己生成的回复词（不含题干）",
      plain: "把总策略损失除以本步生成的回复词数，消除回复长短波动后的词均 RL loss。",
      formula: "loss/per_action_token = loss/sum ÷ batch/action_tokens",
      trend: "同样可正可负，正常在 0 附近小幅震荡。",
      action: "排查量级突跳或 NaN。",
    },
    "adv/frac_pos": {
      label: "advantage sign mix",
      terms: "adv = Advantage（优势值 = 单条得分 − 同题组均分）；pos = 正优势(被鼓励)；neg = 负优势(被惩罚)；zero = 零优势(白跑)",
      plain: "看本步生成的所有词里，多少比例拿到正分被强化、多少拿负分被压制、多少因为同题全对/全错完全没产生梯度。",
      formula: "GRPO 组内中心化：A_j = R_j − mean_group(R)\npos = 占比(A_i > 0)，neg = 占比(A_i < 0)，zero = 占比(A_i == 0)\n（在全部回复词 mask > 0 上统计）",
      trend: "zero 越低算力利用率越高（正常 < 75%）。因错题常比对题长，即使对错条数各半，按词统计时 neg 也可能略高于 pos。",
      action: "zero ≥ 75%（尤其 > 90%）说明大部分采样都在空转，建议开启 DAPO 动态过滤采样（废题重抽）或调整题库难度。",
    },
    "adv/frac_neg": { alias: "adv/frac_pos" },
    "adv/frac_zero": { alias: "adv/frac_pos" },
    "adv/std": {
      label: "advantage std",
      terms: "adv = Advantage（优势值）；std = Standard Deviation（标准差）",
      plain: "当前这一步实际喂给策略梯度的奖惩信号强度。",
      formula: "adv/std = √mean((A_i − mean(A))²)（全部回复词 mask > 0）",
      trend: "二值 0/1 奖励下正常在 0.15 ~ 0.45 波动（例如 16 组里约 4 成混合组时常见 ~0.2 ~ 0.35）。",
      action: "若一路跌近 0，说明组内几乎没有对错区分度，模型已停止学习。",
    },
    "batch/active_action_token_frac": {
      label: "active grad token %",
      terms: "active = 带非零优势(A ≠ 0)的有效词；action_token = 模型生成的回复词；frac = 占比",
      plain: "GPU 有效算力利用率：模型费劲生成的全部回复词里，真正推动权重更新的词占了多少比例？",
      formula: "active_frac = ∑ I[mask_i > 0 且 A_i ≠ 0] ÷ batch/action_tokens",
      trend: "比单看 mixed 组更真实（考虑了每条回复的长短差异）。健康 > 25%，< 10% 说明 9 成采样没贡献梯度。",
      action: "过低时联查 group outcome mix，定位是题太简单（all-ok 太多）还是太难（all-bad 太多）。",
    },
    "batch/active_action_tokens": {
      label: "active vs total tokens",
      terms: "active = 带非零优势的有效回复词数；total (action_tokens) = 本步生成的全部回复词数",
      plain: "本步真正产生梯度的回复词总数，与总生成词数的绝对规模对比。",
      formula: "active = ∑ I[mask_i > 0 且 A_i ≠ 0]\ntotal  = ∑ I[mask_i > 0]",
      trend: "两条线靠得越近，说明有效算力占比越高；随着回答变精简，total 往往先降后稳。",
      action: "若 active 突然掉到接近 0，检查是否整批题全对/全错或 reward 判分失效。",
    },
    "batch/action_tokens": { alias: "batch/active_action_tokens" },
    "entropy/all/mean": {
      label: "policy entropy",
      terms: "policy = 当前策略模型；entropy = 全词表精确香农熵（写词时的备选分布不确定性，单位 nat）",
      plain: "衡量模型在每个回复位置上对全词表的精确香农熵——越接近 0 分布越尖锐确定，越大分布越分散。",
      formula: "单位置精确全词表香农熵：H_i = −∑_{v∈V} π(v|s_i) × ln π(v|s_i)\n换算标尺：H=0 唯一固定 · H=0.69(ln 2)≈2词50/50 · H=2.3(ln 10)≈10词均分",
      trend: "指令模型做数学题常从 0.1~0.5 随训练温和下降到 0.03~0.15。",
      caveat: "仅在后端返回精确全词表熵时上报；当后端未返回全词表熵时，optim/entropy 会回退为 optim/sample_nll，但不会伪装别名到本指标。",
      action: "跌破 0.008 说明彻底僵化丧失探索（熵坍塌）；异常飙破 2.5 说明分布崩坏胡言乱语。",
    },
    "optim/entropy": {
      label: "optim entropy (or sample NLL fallback)",
      terms: "optim/entropy = 训练侧熵统计；若后端返回精确全词表熵则等于 entropy/all/mean，否则回退为 optim/sample_nll",
      plain: "兼容旧版日志的策略熵字段：后端开启精确全词表熵时与 entropy/all/mean 相同；未开启时直接填入 sample_nll（采样词的负对数似然单样本估计），方差高于精确香农熵。",
      formula: "• 有精确全词表熵时：mean(−∑_{v∈V} π(v|s_i) ln π(v|s_i)) = entropy/all/mean\n• 无全词表熵回退时：−mean(ln p_sample(a_i)) = optim/sample_nll",
      trend: "若本曲线与 optim/sample_nll 完全重合，说明当前处于 sample_nll 回退模式（看板不会将其别名到 entropy/all/mean）。",
      action: "需要精确监控熵坍塌及 80/20 分叉熵时，确认训练端开启全词表熵上报。",
    },
    "entropy/fork_top20_mean": {
      label: "decision vs base entropy",
      terms: "fork20 = 熵最高的 Top-20% 词（Fork = 思维岔路口，决定换思路/选解法/反思）；bot80 = 熵较低的 Bottom-80% 常规词；all = 全体均值",
      plain: "把生成词按“选词犹豫度”从高到低拆成两拨：专门看思维岔路口还留没留探索活力，以及常规语法/计算推进写得稳不稳。",
      formula: "将全批所有生成词的香农熵 H_i 降序排列：\nfork20 = mean(前 20% 最高 H_i)\nbot80  = mean(后 80% 较低 H_i)\nall    = 0.2 × fork20 + 0.8 × bot80\n（标尺：0.69 ≈ 2 词均分；0.08 ≈ 主词概率 >98%）",
      trend: "RL 探索主要发生在 fork20。健康训练是 bot80 大幅压低（常规步骤越写越笃定），同时 fork20 缓慢收敛但保留充足空间（如 0.2 ~ 0.6）。",
      action: "① fork20 ≤ 0.08 → 岔路口也只会死背固定套路（思考僵化/熵坍塌）；② bot80 ≥ 0.1 → 连常规句子都拿不准乱选词（语言退化）。",
    },
    "entropy/base_bot80_mean": { alias: "entropy/fork_top20_mean" },
    "entropy/fork_ratio": {
      label: "fork / base entropy",
      terms: "fork = fork20（思维岔路口熵）；base = bot80（常规词熵）；ratio = 两者比值",
      plain: "探索聚焦度：模型在关键解题岔路口的犹豫度，是日常常规词的多少倍。",
      formula: "fork_ratio = fork20 ÷ (bot80 + 1e-8)",
      trend: "训练中常看到 fork20 和 bot80 都在降、但比值反而一路走高（如 9 → 200+），因为分母 bot80 降得快几十倍——代表“常规步骤极果断，探索全聚焦到关键决策点”。",
      caveat: "比值飙到几百通常是好事！但必须配上一张图看 fork20 绝对值，防止分子分母同趋近 0 造成比值虚高。",
      action: "比值跌近 1 ~ 2 说明全篇到处都在随机选词（语言退化）或岔路口失去区分度，立刻排查熵或 KL 失稳。",
    },
    "optim/entropy_cov": {
      label: "entropy collapse risk",
      terms: "entropy collapse risk = 熵下降驱动协方差；cov = Covariance（协方差，衡量 ln p_train 与优势 A 的线性相关性）",
      plain: "在有效且未被 PPO 裁剪的回复词（A ≠ 0 且 unclipped）上，计算对数概率 ln p_train 与优势值 A 的协方差：值为正说明高概率词普遍拿到正优势、低概率词普遍拿到负优势，会直接推动策略熵持续下滑。",
      formula: "仅在有效且未被 PPO 裁剪的回复词（mask > 0、A_i ≠ 0、unclipped）上计算：\nℓ_i = ln p_train(a_i)\nCov(ℓ, A) = mean((ℓ_i − mean(ℓ)) × (A_i − mean(A)))\n理论依据（Cui et al. 2025 Theorem 2，NPG 自然策略梯度近似）：单步熵变 ΔH ≈ −lr × Cov(ℓ, A)",
      trend: "• 接近 0（< 0.03）：策略熵变化平稳；\n• 持续 ≥ 0.03（警惕）或 ≥ 0.08（告警）：高概率词持续受奖、低概率词受罚，策略熵加速收窄；\n• 略微为负（< 0）：低概率新解法拿到正优势，策略熵温和回升。",
      action: "持续 ≥ 0.03（尤其 ≥ 0.08）时，即便绝对熵尚未跌穿也预示快速收窄，建议提高采样温度、减小 lr、加小系数熵正则或启用 Clip-Cov。",
    },
    "optim/entropy_cov_top002_share": {
      label: "entropy cov top-0.02% share",
      terms: "top002 = 有效未裁剪回复词中正协方差排最前的 0.02%（万分之二）；share = 占总正协方差之和的比例",
      plain: "统计在有效且未被 PPO 裁剪的回复词（A ≠ 0 且 unclipped）中，正协方差最大的前 0.02% 词贡献了全部正协方差之和的多少比例。",
      formula: "在有效未裁剪回复词上计算 c_i+ = max((ℓ_i − mean(ℓ))·(A_i − mean(A)), 0)\nshare = sum(Top 0.02% 的 c_i+) ÷ sum(全部 c_i+)",
      trend: "用于诊断熵下降驱动力是否高度集中在极少数高频高优势词上。",
      action: "若占比偏高（如 > 50%）且伴随 optim/entropy_cov ≥ 0.03，可参考 Cui et al. 2025 对最高协方差词启用 Clip-Cov。",
    },
    "optim/clipfrac": {
      label: "PPO clip rate",
      terms: "PPO = 近端策略优化；clip rate = 撞上概率比率限速器的有效词占比；high = 上界裁剪；low = 下界裁剪；total = 合计",
      plain: "PPO 用限速器防止单步把策略改飞，这里看有多少比例的有效词（A ≠ 0）撞上了限速器。",
      formula: "仅在有效词（mask > 0 且 A_i ≠ 0）上统计：\n• PPO（默认 c_low=0.8, c_high=1.2）：\n  high = 占比(r_i > c_high 且 A_i > 0)，low = 占比(r_i < c_low 且 A_i < 0)\n• CISPO（默认 0.0 / 4.0）：不看 A 符号，直接 r_i > c_high / < c_low\ntotal = 占比(high 或 low)",
      trend: "健康训练常在 0.1% ~ 5% 温和区间；high 与 low 大致同量级。",
      action: "total ≥ 15% 或单边 high ≥ 5% 说明单步步子太大，建议调小 lr、减 num_substeps，或用 DAPO 非对称上界（Clip-Higher，如放宽上界到 1.28 给好思路更大涨分空间）。",
    },
    "optim/clip_high_frac": { alias: "optim/clipfrac" },
    "optim/clip_low_frac": { alias: "optim/clipfrac" },
    "optim/seq_clipfrac": {
      label: "seq clip rate (GSPO)",
      terms: "seq = 整条回答序列级；GSPO = Group Sequence Policy Optimization（Qwen3 序列级裁剪）",
      plain: "把整条回答所有词的概率倍数取几何平均（摊到每个词的平均偏离倍数），看整条回答作为整体有多大比例超界。",
      formula: "在有效序列（mean(A_seq) ≠ 0）上，算 s_j = exp(clamp(mean_{t∈j}(Δ_{j,t}), −20, 20))：\n代码内置 GSPO 窄阈值 c_low = 1 − 3e-4 (0.9997)，c_high = 1 + 4e-4 (1.0004)\nseq_clipfrac = 占比((s_j > c_high 且 A_j > 0) 或 (s_j < c_low 且 A_j < 0))",
      trend: "因 GSPO 阈值是极窄的 ±3e-4/4e-4（不是 PPO 的 ±0.2！），健康 RL 里 seq_clipfrac 常在 15% ~ 45%，远高于 token 级 clipfrac。",
      caveat: "看到 20%–40% 别被吓到——这是 ±0.0004 超敏感序列标尺下的正常水平。",
      action: "持续 ≥ 55%（尤其 ≥ 80%）才说明整句分布明显偏离采样策略，可调小 lr 或减 substep。",
    },
    "optim/sample_nll": {
      label: "sample vs train NLL",
      terms: "NLL = Negative Log-Likelihood（负对数似然，即语言模型交叉熵损失）；sample = 推理端；train = 训练端",
      plain: "衡量模型对自己写出的这批词有多“意外”（越接近 0 越笃定），两条线对照训推两端认不认可彼此的输出。",
      formula: "sample_nll = −mean(ln p_sample(a_i))\ntrain_nll  = −mean(ln p_train(a_i))\n换算：平均单字置信度 ≈ exp(−NLL)（0.093≈91%，0.693≈50%）；PPL = exp(NLL)\n恒等式：train_nll − sample_nll = optim/kl_sample_train_v1",
      trend: "同策略（on-policy）下 sample_nll 数值上几乎等于策略熵；两条线应紧紧贴合。",
      action: "若 train_nll 明显高于 sample_nll（两线张嘴），说明训练端觉得采样端的回答“很意外”，查权重同步、模板或单步步幅。",
    },
    "optim/train_nll": { alias: "optim/sample_nll" },

    // =========================================================================
    // 3. Optimizer & Weights (学习率、梯度裁剪、相对步长、Logit、AdamW 与 LoRA)
    // =========================================================================
    "optim/lr": {
      label: "learning rate",
      terms: "lr = Learning Rate（学习率）",
      plain: "当前优化器更新权重时使用的步长系数（新权重 = 旧权重 − lr × 缩放后梯度）。",
      formula: "Δθ = −lr × (m_hat / (√v_hat + ε) + weight_decay × θ)",
      trend: "用于核对生效的学习率及热身/衰减曲线（Full-FT RL 常用 1e-6 ~ 5e-6；LoRA 常用 1e-5 ~ 1e-4）。",
      action: "若数值掉为 0 或与配置差一个数量级，立刻核对启动参数与 lr 调度器。",
    },
    "optim/grad_norm": {
      label: "grad norm",
      terms: "grad norm = 梯度全局 L2 范数；pre = 裁剪前均值；max = 多微步最大裁剪前梯度；post = 裁剪后实际更新范数",
      plain: "反向传播算出来的“推力”有多大，以及安全阀（grad_clip_norm）有没有稳稳把它按住。",
      formula: "‖g‖₂ = √(∑ g_k²)\ng_post = g × min(1, grad_clip_norm / ‖g‖₂)",
      trend: "正常应平稳无突刺；post 绝不应超过设定的 grad_clip_norm（如 1.0）。",
      caveat: "在 sum-loss（全批词直接求和而非平均）下，batch 几十万词会导致裁剪前 grad_norm 天然高达 1万~4万，这完全正常！重点看裁剪后是否稳在 1.0、裁剪前有无相对平时突然暴涨 > 5×。",
      action: "若 pre 突然暴涨 > 5× 中位数或 post 出现毛刺/NaN，立刻查是否出现极端正尾 IS 词或数据损坏。",
    },
    "optim/grad_norm_max": { alias: "optim/grad_norm" },
    "optim/post_clip_grad_norm": { alias: "optim/grad_norm" },
    "optim/grad_clipped_frac": {
      label: "grad clip hit rate",
      terms: "grad_clipped_frac = 触发梯度裁剪上限的微步(substep)占比",
      plain: "有多少比例的优化器更新撞上了 grad_clip_norm 安全阀。",
      formula: "grad_clipped_frac = mean(I[‖g_pre‖₂ > grad_clip_norm])",
      trend: "mean-loss 下通常期望 < 20%；但在 Tinker sum-loss 下（原生梯度几万 vs 上限 1.0），恒为 1.0（100%）是完全正常的预期行为。",
      caveat: "sum-loss 下看到 1.0 不要误判为梯度爆炸——只要 post_clip_grad_norm 稳在 1.0 且无尖峰即可；反而如果一直为 0，要确认是不是忘了传 grad_clip_norm。",
      action: "若为 mean-loss 且长期 > 50%，可调小 lr 或检查 advantage 尺度。",
    },
    "optim/grad_clip_ratio": {
      label: "grad clip scale",
      terms: "grad_clip_ratio = 梯度裁剪缩放系数（裁剪后 ÷ 裁剪前）",
      plain: "安全阀把原始梯度缩小了多少倍（1.0 表示没裁剪，5e-5 表示缩小了 2 万倍）。",
      formula: "grad_clip_ratio = mean(min(1, grad_clip_norm / ‖g_pre‖₂))",
      trend: "和裁剪前 grad_norm 呈倒数关系，平稳即可。",
      action: "若突然暴跌一个数量级，对应裁剪前梯度出现剧烈尖峰。",
    },
    "optim/param_norm": {
      label: "weight L2 norm",
      terms: "param_norm = 所有可训练权重的全局 FP32 L2 范数",
      plain: "模型全部可训练参数的“总体重”，用来监控权重有没有整体膨胀发散。",
      formula: "‖θ‖₂ = √(∑ θ_k²)（跨 DP/TP/PP/EP 分片全局归约）",
      trend: "全参大模型（如 Qwen3-4B 约 1718）单步只改万分之一，曲线看起来几乎是一条水平线；想看单步改动幅度请搭配下一张 update / weight ratio。",
      action: "若单调陡升说明权重持续膨胀，考虑调大 weight_decay 或减小 lr。",
    },
    "optim/update_to_weight_ratio": {
      label: "update / weight ratio",
      terms: "update = 单步参数实际改变量 ‖Δθ‖₂；weight = 参数自身大小 ‖θ‖₂",
      plain: "每一步“减肥/增重”占模型总体重的百分比（Pretrain / Full-FT 步长黄金尺）。",
      formula: "Δθ = lr × (m_hat / (√v_hat + ε) + weight_decay × θ)\nupdate_to_weight_ratio = ‖Δθ‖₂ ÷ (‖θ‖₂ + 1e-12)\n（Full-FT 下每 10 个 optim step 采样一次）",
      trend: "Full-FT 稳态通常在 1e-5 ~ 1e-4 量级（每步约改动万分之一）。",
      action: "飙破 1e-3 说明学习率偏大、权重剧烈震荡；跌破 1e-7 说明几乎没在更新。",
    },
    "optim/update_norm": {
      label: "weight update norm",
      terms: "update_norm = 单步参数实际更新量的全局 L2 范数 ‖Δθ‖₂",
      plain: "这一步优化器真正把权重向量挪动了多远（绝对步长）。",
      formula: "‖Δθ‖₂ = √(∑ (lr × (u_k + weight_decay × θ_k))²)",
      trend: "结合 param_norm 看相对比例（update / weight ratio）更直观。",
      action: "突然暴涨说明学习率或 AdamW 更新量出现异常跳变。",
    },
    "optim/z_loss": {
      label: "logit shift (z-loss)",
      terms: "logit = 最后一层 Softmax 前的词表原始打分；z-loss = Softmax 归一化分母对数的平方均值（OLMo 2 / PaLM）",
      plain: "盯住最后一层原始打分有没有全员整体往上/往下平移漂移——防止分数越跑越大撑爆半精度。",
      formula: "z_loss = mean((ln ∑_{v∈V} exp(z_v))²)\n（统计范围：整条序列全部标签位置 Prompt + Action，不含 vocab padding）",
      trend: "不同预训练底座初始基线不同（如 Qwen3-4B 起始就在 2000~2500），**绝对值大不代表有病**，重点盯是否相对 Step 0 成倍飙升。",
      action: "若相对 Step 0 持续翻倍上涨且伴随 max |logit| 逼近 85+，应降 lr 或加微小 z-loss 正则。",
    },
    "optim/logit_max_abs": {
      label: "max output |logit|",
      terms: "logit = 词表原始打分；max_abs = 最大绝对值",
      plain: "整批所有位置上，词表原始打分绝对值的最大值——用来监测输出层打分是否失控膨胀，防止半精度（BF16）尾数变粗与数值失稳。",
      formula: "logit_max_abs = max_{i, v} |z_{i,v}|（Prompt + Action 全位置）",
      trend: "健康应在 < 85（Qwen3-4B 常见 60~75）。未做减 max 稳定化的原始 exp(z) 在 BF16/FP32 下超过 88.7 即直接上溢为 Inf；即便 Softmax/logsumexp 做了减 max 平移，当 |z| 到达 85~120 时，BF16 仅 7 位尾数的量化步长（1 ULP 已达 0.5~1.0）也会导致明显精度退化与反向梯度失稳。",
      action: "≥ 85 提高警惕，≥ 120 立刻降 lr、检查权重与激活幅度，或加小系数 z-loss 抑制 logit 膨胀。",
    },
    "optim/adam_g2v_ratio": {
      label: "AdamW update health",
      terms: "g2v = g-to-v（g / √v，2 是英文 to 谐音，不是 g²/v）；rms(u) = 归一化更新步长均方根(Root Mean Square)；ε-dom = 满足 √v_hat < ε 的参数占比",
      plain: "AdamW 优化器状态三项核心指标：g/√v 在 optimizer.step 执行前，用上一步的二阶矩状态 v_{t-1} 逐坐标归一化当前裁剪后梯度，判断当前梯度是否相对历史尺度发生突跳（避免在 step 后把当前梯度混入分母造成失真）；rms(u) 衡量实际归一化更新向量 u 的均方根幅度；ε-dom 统计分母被常数 ε 主导的参数比例。",
      formula: "• g/√v   = RMS(g_clip / (√v_hat_{t-1} + ε))（step 前逐坐标用上一步 v_{t-1} 计算，避免梯度裁剪自包含失真）\n• rms(u) = √mean((m_hat_t / (√v_hat_t + ε))²)（β₁=0.9, β₂=0.95 下 Cauchy-Schwarz 理论上界 ≈ 1.165）\n• ε-dom  = 占比(√v_hat_t < ε)",
      trend: "• g/√v：稳态接近 1.0，正常 < 3.0；\n• rms(u)：稳态常在 0.1 ~ 0.9（正常 < 0.95，警惕 ≥ 0.95，告警 ≥ 1.1）；\n• ε-dom：正常 < 25%。",
      caveat: "全参大模型词表嵌入层（embedding / lm_head）中大量生僻词在单轮训练里未出现、梯度恒为 0，会自然贡献约 10% ~ 20% 的 ε-dom 基线底噪，并非数值下溢 Bug。",
      action: "① g/√v 长期 ≥ 3 → β₂ 反应过慢跟不上梯度突变，可调小 β₂（如 0.95）或降 lr；② rms(u) ≥ 0.95 逼近理论上界 → 梯度方向高度持续同向或二阶矩滞后，检查梯度突变与 β₁/β₂；③ ε-dom 扣除词表底噪后仍 ≥ 25% → 检查梯度是否下溢或调小 adam_eps（如 1e-8）。",
    },
    "optim/adam_rms_update": { alias: "optim/adam_g2v_ratio" },
    "optim/adam_eps_dom_frac": { alias: "optim/adam_g2v_ratio" },
    "optim/lora_b_over_a_norm_ratio": {
      label: "LoRA B / A norm ratio",
      terms: "LoRA = 低秩外挂矩阵（ΔW = B·A）；Frobenius 范数 ‖·‖_F = 矩阵所有元素平方和开根号（矩阵总大小）",
      plain: "衡量外挂矩阵 B 相对 A 长大了多少——反映 LoRA 低秩旁路的学习进度与尺度是否失衡。",
      formula: "B/A = √(∑ ‖B_l‖_F²) ÷ (√(∑ ‖A_l‖_F²) + 1e-12)（全局聚合）",
      trend: "初始化 B = 0，训练中应从 0 平滑爬升（常见 0.1 ~ 2.0）。",
      action: "若飙升 > 5 说明 B 过度放大、学习率可能偏大。",
    },
    "optim/lora_effective_rank_util": {
      label: "LoRA effective rank %",
      terms: "eRank/r = 香农有效秩利用率（占总秩 r 的比例，量纲 0–1）",
      plain: "把 LoRA 低秩更新 ΔW = B·A 的奇异值做归一化熵，衡量分配的 r 个秩维度实际被均匀利用了多少比例。",
      formula: "对 B·A 做精确 r×r QR-SVD 得奇异值 σ_1 ≥ … ≥ σ_r，p_k = σ_k / ∑ σ_j：\neRank/r = exp(−∑ p_k · ln p_k) ÷ r ∈ (0, 1]\n（最多均匀抽 8 对层，每 50 步算一次）",
      trend: "0.30 ~ 0.85 最均衡；越高说明 r 个秩维度用得越满。",
      action: "长期 ≥ 0.90（尤其 ≥ 0.96）说明当前 lora_rank 接近饱和，可适当增大 rank。",
    },
    "optim/lora_stable_rank": {
      label: "LoRA stable rank",
      terms: "sRank = 稳定秩（‖ΔW‖_F² ÷ ‖ΔW‖_2²，量纲 [1, r]）",
      plain: "衡量 LoRA 更新矩阵 ΔW = B·A 的能量分布在多少个独立奇异方向上（1.0 表示完全塌缩成秩-1，越大表示多方向协同更新）。",
      formula: "对 B·A 做精确 r×r QR-SVD 得奇异值 σ_1 ≥ … ≥ σ_r：\nsRank = (∑ σ_k²) ÷ σ_1² ∈ [1, r]\n（最多均匀抽 8 对层，每 50 步算一次）",
      trend: "健康运行应显著高于 1.5（正常 > 1.5，警惕 ≤ 1.5，告警 ≤ 1.15）。",
      action: "若跌近 1.0，说明 LoRA 退化成单方向秩-1 坍塌，检查 lr、初始化或数据多样性。",
    },

    // =========================================================================
    // 4. Reproducibility, Groups, Format, Length & Multi-turn / MoE
    // =========================================================================
    "repro/group_unique_response_frac": {
      label: "unique responses / grp",
      terms: "repro/ = 确定性复现；unique = 互不相同；grp = 同题一组采样（如 8 条）",
      plain: "同一道题采样 8 次，是不是真的生成了 8 种不同草稿——用来抓随机种子写死导致的“复制粘贴坍塌”。",
      formula: "unique_frac = mean_p(#{第 p 组内互异的回复 token 序列} ÷ G_p)",
      trend: "健康应在 0.8 ~ 1.0（最低 > 0.5）。",
      action: "若跌至 1/G（如 0.125），说明同组 8 条采得一模一样，GRPO 优势全为 0 无法学习，查采样 seed 或 temperature。",
    },
    "env/all/by_group/unique_response_frac": { alias: "repro/group_unique_response_frac" },
    "repro/logprob_exact_match_frac": {
      label: "exact logprob match",
      terms: "<1e-6 (logprob_exact_match_frac) = |Δ| < 1e-6 容差一致占比；0-ULP (logprob_zero_ulp_frac) = 逐位完全相等 Δ == 0.0 占比；step0 = 纯 substep-0 的 |Δ| < 1e-6 占比",
      plain: "衡量推理端与训练端对同一批词算出的对数概率对齐程度：<1e-6 允许百万分之一容差，0-ULP 要求浮点二进制位严格相等（零误差）。",
      formula: "• <1e-6 (logprob_exact_match_frac) = 占比(|ln p_train(a_i) − ln p_sample(a_i)| < 1e-6)\n• 0-ULP (logprob_zero_ulp_frac)    = 占比(ln p_train(a_i) == ln p_sample(a_i)，即 Δ_i == 0.0)\n• step0 (tim_substep0_exact_match) = 仅 substep == 0 上的 |Δ_i| < 1e-6 占比",
      trend: "确定性模式下 <1e-6 常见 40% ~ 80%+；若 <1e-6 很高但 0-ULP 偏低，说明两端只差几个最小浮点精度位（ULP 舍入差）。",
      action: "若从 50%+ 突然跌破 5%，排查算子非确定性、注意力后端差异或权重同步错位。",
    },
    "repro/logprob_zero_ulp_frac": {
      label: "0-ULP logprob match",
      terms: "0-ULP = Zero Units in the Last Place（浮点二进制位严格一致，Δ == 0.0）；zero_ulp_frac = 逐位相等 token 占比",
      plain: "严格检查推理端与训练端算出的对数概率是否完全逐位相等（误差严格为 0.0，不含 1e-6 容差）。",
      formula: "zero_ulp_frac = 占比(ln p_train(a_i) == ln p_sample(a_i)，即 Δ_i == 0.0) ∈ [0, 1]",
      trend: "数值必然 ≤ repro/logprob_exact_match_frac（|Δ| < 1e-6）；两者之差反映仅有微小 ULP 浮点舍入差异的词占比。",
      action: "用于严格确定性复现验证：若开启确定性内核后 0-ULP 异常骤降，排查内核版本、归约顺序或 BF16/FP32 转换路径。",
    },
    "repro/tim_substep0_exact_match_frac": { alias: "repro/logprob_exact_match_frac" },
    "repro/batch_prompt_hash": {
      label: "batch prompt hash",
      terms: "hash = 数字指纹；batch_prompt = 本步抽到的全部题目序列",
      plain: "把本步抽到的所有题干按顺序算成一个 52 位指纹，用来核对两次复现实验在同一步拿到的题目是否完全一模一样。",
      formula: "int(sha256(按顺序拼接的每组首轮 prompt token IDs)[:13], 16)",
      trend: "哈希数值大小本身毫无意义！只在双实验 Compare 对比确定性复现时，核对两线是否逐点重合。",
      action: "两次同配置复现若在某步指纹分叉，说明数据加载器随机种子或并发排序存在非确定性。",
    },
    "env/all/by_group/frac_mixed": {
      label: "group outcome mix",
      terms: "by_group = 按题目分组；mixed = 有对有错（混合组）；all-ok (all_good) = 全对组；all-bad = 全错组",
      plain: "GRPO 的燃料表：只有 mixed（同题 8 条里有对有错）能产生非零相对梯度，全对和全错的组梯度全为 0。",
      formula: "组内得分阈值 good_thresh = 0.5：\n• all-ok：组内全相等且 ≥ 0.5\n• all-bad：组内全相等且 < 0.5\n• mixed：组内得分有差异（三者之和 = 1.0）",
      trend: "健康训练 mixed 应维持在 30% ~ 50%；随模型变强，all-bad 下降、all-ok 上升。",
      action: "mixed ≤ 15% 需干预：① all-ok 过高 → 题太简单，换更难题库；② all-bad 过高 → 题太难或截断太重。",
    },
    "env/all/by_group/frac_all_good": { alias: "env/all/by_group/frac_mixed" },
    "env/all/by_group/frac_all_bad": { alias: "env/all/by_group/frac_mixed" },
    "env/all/by_group/reward_std_mean": {
      label: "within-group reward std",
      terms: "by_group = 按题分组；reward_std_mean = 每题组内得分标准差的均值",
      plain: "平均每道题的 8 次采样之间分数拉开了多大差距——越接近 0 说明同题结果趋同、GRPO 没得比。",
      formula: "mean_p(std_pop(第 p 组内 G 条轨迹得分))",
      trend: "二值 0/1 奖励下，混合组占比 40% 时常见 0.12 ~ 0.25。",
      action: "持续跌近 0 时联查 group outcome mix，确认是练透了还是全军覆没。",
    },
    "env/all/has_boxed": {
      label: "format compliance",
      terms: "boxed (has_boxed) = 回复中包含合法 \\boxed{...} 最终答案的占比；format (env/all/format) = 原生环境判分器给出的格式合规率",
      plain: "统计模型是否按任务要求输出合法格式的最终答案（数学题看 \\boxed{} 提取率，tinker-cookbook 原生环境看 env/all/format）。",
      formula: "• boxed  = 占比(回复中提取出合法 \\boxed{...} 或 \\fbox{...})\n• format = mean(每条轨迹的环境 format 0/1 得分)",
      trend: "健康训练应快速爬升并稳在 80% ~ 95%+。",
      action: "偏低时先看 truncation rate（trunc）：① 若截断高 → 没写完，加大 max_tokens；② 若没截断仍不合规 → 检查 Prompt 格式指令或判分规则。",
    },
    "env/all/format": {
      label: "format compliance",
      terms: "format = tinker-cookbook 原生环境判分器输出的格式合规标记均值",
      plain: "统计本步全部轨迹中满足环境指定输出格式（如 \\boxed{}、XML 标签或结构化模板）的比例。",
      formula: "env/all/format = mean(每条轨迹的环境 format 0/1 得分) ∈ [0, 1]",
      trend: "健康训练应保持在 85% ~ 100%（正常 > 0.85，警惕 ≤ 0.85，告警 ≤ 0.50）。",
      action: "≤ 0.85 时先查 trunc（是否因长度截断导致结尾缺失）；若未截断仍偏低，检查系统提示词格式要求与格式奖励权重。",
    },
    "env/all/ac_tokens_correct_mean": {
      label: "response len (ok / bad)",
      terms: "ac_tokens = action tokens（模型生成的回复词数）；correct = 答对题(R ≥ 0.5)；wrong = 答错题(R < 0.5)",
      plain: "对比“做对的题平均写多长”和“做错的题平均写多长”，检查有没有用废话拉长回答（Dr.GRPO 长度偏置诊断）。",
      formula: "correct = mean(L_ep | R_ep ≥ 0.5)\nwrong   = mean(L_ep | R_ep < 0.5)",
      trend: "数学长推理中常见对题越写越精简，错题因卡壳兜圈子偏长。",
      action: "若“对题越来越长而错题变短”，警惕模型靠凑字数钻空子（Reward Hacking）；若错题长期顶死上限，结合 Traces 看是否陷入复读。",
    },
    "env/all/ac_tokens_wrong_mean": { alias: "env/all/ac_tokens_correct_mean" },
    "env/all/len_wrong_over_correct": {
      label: "wrong / correct len",
      terms: "len_wrong_over_correct = 答错平均长度 ÷ 答对平均长度",
      plain: "错题比对题长几倍。原始 GRPO 按词求平均时，错题写越长、单字挨罚越轻，容易纵容模型不会做就写废话拖字数。",
      formula: "len_ratio = mean(L_ep | R_ep < 0.5) ÷ mean(L_ep | R_ep ≥ 0.5)",
      trend: "数学 RL 中后期对题压缩到 ~2000 词而错题撞 4096 上限时，比值自然在 1.3 ~ 1.9 之间；健康 < 2.0。",
      action: "≥ 2.0（尤其 ≥ 3.0）说明错题严重冗长，可检查长度归一化（Dr.GRPO）或去 Traces 抽查长错题。",
    },
    "env/all/frac_truncated": {
      label: "trunc / rep / idle",
      terms: "trunc = 达到 max_tokens 长度上限被截断的占比；rep20 (seq_rep_20) = 单轮连续 20-gram 重复率；rep40 (repeat_40gram_token_frac) = 单轮 40-gram 重复覆盖词占比；idle = 多轮连续两轮输出完全相同的空转率",
      plain: "同屏监控四类采样退化：达到 token 长度上限未写完（trunc）、20-gram 连续重复（rep20）、40-gram 大段死循环（rep40）以及多轮相邻轮次完全相同空转（idle）。",
      formula: "• trunc = 占比(stop_reason ∈ {length, max_tokens} 或触发长度截断标记)\n• rep20 = mean_turn(1 − |unique 20-grams| ÷ (L − 19))（Welleck et al. ICLR 2020）\n• rep40 = 单轮内被出现 ≥ 2 次的 40-gram 覆盖的 token 占比（Yeo et al. 2025 Alg. 1）\n• idle  = 占比(多轮相邻两轮回复 token 完全相同)",
      trend: "思考型模型初期 trunc 常较高，健康 RL 会逐步压低；rep20 正常 < 0.15、rep40 正常 < 0.10；单轮任务 idle 恒为 0。",
      action: "trunc ≥ 50% 建议加大 max_tokens；rep20 ≥ 0.15 或 rep40 ≥ 0.10 去 Traces 核查复读轨迹并检查熵坍塌；idle ≥ 5% 检查多轮工具返回与停止条件。",
    },
    "env/all/seq_rep_20": {
      label: "20-gram repetition (seq-rep-20)",
      terms: "seq_rep_20 = Welleck et al. (ICLR 2020) seq-rep-n（n = 20，同 Open-R1 标准），按单轮回复计算的连续 20-gram 重复率",
      plain: "衡量模型单轮回复中连续 20 个 token 片段的重复比例：0 表示完全不重复，越接近 1 表示整段回复在反复循环。相比旧版 8-gram，20-gram 窗口能避免把数学推导中正常复用的短公式误报为死循环。",
      formula: "对单轮长度 L ≥ 20 的回复，提取全部 M = L − 19 个连续 20-gram：\nseq_rep_20(turn) = 1 − |去重后的 20-gram 集合| ÷ (L − 19)（L < 20 记 0）\n全批对各回复轮次求均值 ∈ [0, 1]",
      trend: "健康长推理通常 < 0.10（正常 < 0.15，警惕 ≥ 0.15，告警 ≥ 0.35）。",
      action: "持续 ≥ 0.15（尤其 ≥ 0.35）说明出现明显段落级重复，去 Traces 抽查长轨迹，检查策略熵是否过低或需要调高采样温度。",
    },
    "env/all/repeat_40gram_token_frac": {
      label: "40-gram loop token %",
      terms: "repeat_40gram_token_frac = Yeo et al. 2025 (arXiv:2502.03373 Alg. 1) 单轮回复中被“出现 ≥ 2 次的 40-gram”覆盖的 token 占比",
      plain: "统计单轮回复中有多少比例的 token 落在至少重复出现 2 次的 40-token 长片段内，专门精准检测长思维链中的整句/整段死循环。",
      formula: "对每轮长度 L ≥ 40 的回复，找出出现次数 ≥ 2 的所有 40-gram，并标记其覆盖的全部 token 位置：\nrepeat_40gram_token_frac = 被标记的重复 token 数 ÷ 总回复 token 数 ∈ [0, 1]（L < 40 记 0）",
      trend: "健康运行应接近 0（正常 < 0.10，警惕 ≥ 0.10，告警 ≥ 0.25）。",
      action: "持续 ≥ 0.10 说明模型已进入大段复读死循环，去 Traces 核查长错题，排查熵坍塌、KL 失稳或采样温度过低。",
    },
    "env/all/repeat_8gram_frac": {
      label: "8-gram repeat (legacy)",
      terms: "repeat_8gram_frac = 旧版复读指标：单条回复含任一 8-token 短语出现 ≥ 4 次的轨迹占比",
      plain: "旧版二值 8-gram 重复指标，新版实验已由 env/all/seq_rep_20 与 env/all/repeat_40gram_token_frac 替代。",
      formula: "repeat_8gram_frac = 占比(单条回复内存在任一 8-gram 出现 ≥ 4 次)",
      trend: "在 3000–4000 词长数学推理里，常见短语和 LaTeX 片段出现 4 次非常普遍，基线常在 0.85–1.0（误报率高）。",
      action: "新版运行请看 rep20（seq_rep_20）和 rep40（repeat_40gram_token_frac）；旧版运行仅盯相对基线的突然拉升并去 Traces 核实。",
    },
    "env/all/idle_turn_frac": { alias: "env/all/frac_truncated" },
    "env/all/loss_mask_ratio": {
      label: "trained token share",
      terms: "loss_mask_ratio = 轨迹级回复词占总词数比例（ac ÷ (ac + ob)）；真正检查训练 mask 请对照 batch/action_token_frac",
      plain: "衡量整段对话里“模型自己生成的部分”占“题干 + 生成”总长度的比例，用来防止把题干算进训练或把回复全掩掉。",
      formula: "env/all/loss_mask_ratio = total_ac_tokens ÷ (total_ac_tokens + total_ob_tokens)\n（多轮下 ob 为各轮累计观测和；精确训练 mask 占比见 batch/action_token_frac）",
      trend: "短题干(~100词)+长CoT(~3000词)数学题下自然在 0.94 ~ 0.98；短问答约 0.2 ~ 0.6。",
      action: "若接近 0（回复全被掩掉）或等于 1.0（连 Prompt 都没掩），立刻停训检查 Loss Mask 拼接逻辑！",
    },
    "env/all/wo_obs_response_length": {
      label: "pure assistant tokens",
      terms: "wo_obs = without observation（剔除工具/环境返回的观测文本）",
      plain: "多轮 Agent 场景下，去掉网页/终端/工具输出后，模型自己真正写出来的回复长度。",
      formula: "wo_obs_response_length = mean(单条轨迹仅助手轮次 token 数)",
      trend: "避免超长工具日志掩盖模型真实思考长度变化。",
      action: "异常暴涨或暴跌时抽查多轮 Traces 看是否出现空回复或长废话。",
    },
    "env/all/tito_session_mismatch_rate": {
      label: "TITO prefix mismatch",
      terms: "TITO = Token-In-Token-Out（多轮直接透传原始 token ID，不转回文字重分词）",
      plain: "多轮对话如果把 token 转回文本拼上工具返回再重分词，字符边界可能切出不同 token ID 导致训推错位；这里监控前缀错位比例。",
      formula: "mismatch_rate = 占比(重分词前缀 token IDs ≠ 采样记录 token IDs)",
      trend: "理想严格为 0。",
      action: "只要 > 0 说明多轮 Chat Template 拼接有损，必须修复 TITO 透传逻辑，否则 TIM KL 必炸。",
    },
    "routing/ep_imbalance": {
      label: "MoE routing health",
      terms: "MoE = 混合专家架构；EP = Expert Parallel（专家并行）；imbalance = 负载不均衡度；confidence = 路由器选专家的置信度",
      plain: "监控 MoE 架构下各个专家有没有“有的忙死、有的闲死”（路由坍塌），以及路由器分配专家时拿不拿得准。",
      formula: "ep_imbalance = max_expert_tokens ÷ mean_expert_tokens",
      trend: "imbalance 越接近 1.0 越均衡；confidence 应平稳无骤降或顶死 1.0。",
      action: "imbalance 持续升高说明专家坍塌，检查辅助负载均衡损失或路由温度。",
    },
    "routing/confidence": { alias: "routing/ep_imbalance" },
    "max_vio/mean": {
      label: "MoE max violation",
      terms: "max_vio = max violation（MoE 专家负载最大超标违背度）",
      plain: "最忙的那位专家比“理想平均负载”超标了多少比例。",
      formula: "max_vio = (max_expert_load − avg_expert_load) ÷ avg_expert_load",
      trend: "越接近 0 越均衡（一般 < 0.2 良好）。",
      action: "持续飙高说明少数专家过载，拖慢训练吞吐且易引起路由退化。",
    },

    // =========================================================================
    // 5. Async & Staleness (异步 RL 条件板块)
    // =========================================================================
    "staleness/rollout/mean": {
      label: "async rollout staleness",
      terms: "staleness = 陈旧度（采样权重落后当前训练权重多少步）；flight (in_flight) = 生成在途期间的滞后；queue (in_queue) = 采完后排队等训的滞后",
      plain: "异步 RL 流水线的样本新鲜度指标：衡量数据采样权重落后当前训练权重多少步，并精确拆分为“推理生成期间滞后（in_flight）”与“入队等待训练滞后（in_queue）”两部分。",
      formula: "rollout = max_{token}(trained_version − token_version)\n精确恒等式：rollout == in_flight + in_queue（每条轨迹与全批均值均严格成立）\n• in_queue  = min(rollout, max(0, trained_version − policy_end_version))\n• in_flight = rollout − in_queue",
      trend: "理想均值 < 4；flight 高说明单条生成耗时长或推理侧慢，queue 高说明推理产得比训练快、样本在队列积压。",
      action: "滞后持续拉大（≥ 16）会造成严重 off-policy 偏差，需调整推训 GPU 配比或收紧 max_staleness。",
    },
    "staleness/rollout/max": { alias: "staleness/rollout/mean" },
    "staleness/rollout/in_flight/mean": {
      label: "in-flight rollout staleness",
      terms: "in_flight = 轨迹从开始采样到生成结束期间，训练权重前进的步数",
      plain: "衡量推理生成本身耗时带来的权重滞后（即一条轨迹还没写完时，训练侧已经往前更新了多少步）。满足精确恒等式 rollout == in_flight + in_queue。",
      formula: "in_flight = rollout − in_queue（其中 rollout == in_flight + in_queue 严格成立）\n全批取全部 shipped 轨迹的均值（mean）或最大值（max）",
      trend: "与生成长度和推理并发耗时正相关；若 in_flight 占总 rollout 滞后的绝大部分，瓶颈在推理生成速度。",
      action: "持续偏高时，检查推理侧并发拥堵、超长拖尾回复或增加推理卡数。",
    },
    "staleness/rollout/in_flight/max": { alias: "staleness/rollout/in_flight/mean" },
    "staleness/rollout/in_queue/mean": {
      label: "in-queue rollout staleness",
      terms: "in_queue = 轨迹生成完毕后，在训练队列里排队等待消费期间，训练权重前进的步数",
      plain: "衡量推理端吐出轨迹后、在队列中排队等待训练器消化所积累的额外滞后。满足精确恒等式 rollout == in_flight + in_queue。",
      formula: "in_queue = min(rollout, max(0, trained_version − policy_end_version))\n精确恒等式：rollout == in_flight + in_queue",
      trend: "理想接近 0；若 in_queue 持续升高，说明推理产出明显快于训练消费速度，样本在缓冲队列中积压过期。",
      action: "持续偏高时，缩减推理并发上限、减小缓冲队列容量，或把部分推理卡划给训练端。",
    },
    "staleness/rollout/in_queue/max": { alias: "staleness/rollout/in_queue/mean" },
    "staleness/in_flight/mean": { alias: "staleness/rollout/in_flight/mean" },
    "staleness/in_queue/mean": { alias: "staleness/rollout/in_queue/mean" },
    "staleness/rollout/dropped": {
      label: "dropped stale rollouts",
      terms: "staleness/rollout/dropped = 队列中因全部 token 均超过 max_staleness 而被直接丢弃的轨迹条数（计数，非比例）",
      plain: "统计本 rollout 窗口内有多少条排队中的轨迹因为所有可训练 token 都超过最大允许陈旧度 max_staleness 而整条作废丢弃。",
      formula: "staleness/rollout/dropped = count(队列中全部 token 均超过 max_staleness 的丢弃轨迹数)",
      trend: "理想严格为 0；只要持续 > 0 说明不仅浪费推理算力，还会优先丢弃生成慢的长轨迹造成长度选择偏差。",
      action: "若持续 > 0，检查 in_queue 是否积压严重，适当降低推理并发、加速训练端或放宽 max_staleness。",
    },
    "staleness/token/masked": {
      label: "stale masked token %",
      terms: "staleness/token/masked = 送入训练的轨迹中因超过 max_staleness 而被屏蔽（loss mask 置 0）的 token 占比（0–1）",
      plain: "在混合版本或跨步长轨迹中，衡量有多少比例的可训练回复 token 因采样版本落后超过 max_staleness 而在送训前被掩码屏蔽掉。",
      formula: "staleness/token/masked = masked_stale_tokens ÷ (kept_tokens + masked_stale_tokens) ∈ [0, 1]",
      trend: "理想为 0；相比整条丢弃（dropped），token 级掩码只屏蔽超期前缀词、保留新鲜后缀词，但比例过高仍会损失有效梯度。",
      action: "比例持续偏高时，联查 staleness/rollout/mean 与 in_flight / in_queue 定位滞后来源，调整推训配比或 max_staleness。",
    },
    "staleness/token/mean": {
      label: "async token staleness",
      terms: "token staleness = 词级平均权重版本滞后",
      plain: "比整句级更细粒度地看每个生成词落后当前训练权重多少个版本（流式热更新场景核心指标）。",
      formula: "mean_i(weight_version_train − weight_version_at_token_i)",
      trend: "数值越大说明长推理跨越了越多权重版本。",
      action: "飙高时结合 IS ESS 与 TIM KL 检查是否影响稳定。",
    },
    "weight_version/mixed_version_ratio": {
      label: "mixed-version seq %",
      terms: "mixed-version = 单条回答生成途中经历了权重热更新、跨多个权重版本",
      plain: "有多少比例的回答“写到一半被热替换了新权重”（前半句旧模型写、后半句新模型写）。",
      formula: "占比(单条轨迹内存在 > 1 个权重版本号)",
      trend: "热更新越频繁、回答越长，该比例越高。",
      action: "比例过高且伴随 IS 裁剪恶化时，适当拉长权重推送间隔或暂停中途热切。",
    },
    "staleness/stale_drop_rate": {
      label: "stale sample drop %",
      terms: "stale_drop_rate = 因超过最大允许陈旧度而被丢弃的样本占比",
      plain: "有多少采出来的回答因为“放太久过期”被直接扔掉了。",
      formula: "占比(staleness_j > max_staleness 被丢弃的轨迹)",
      trend: "理想接近 0（正常 < 5%）。",
      caveat: "高丢弃率极易引发“长度选择偏差”：长回答生成慢更容易过期被扔，导致只剩短回答拿去训，模型越学越短视！",
      action: "≥ 5% 说明推训产能严重失衡，需加推理卡或放宽 max_staleness。",
    },
    "batch/stale_drop_rate": { alias: "staleness/stale_drop_rate" },
    "trainer/idle_ratio": {
      label: "trainer idle bubble",
      terms: "idle_ratio = 训练器空等数据的空闲时间占比（气泡）",
      plain: "异步训练 GPU 有多少时间在干坐着等推理侧吐新数据。",
      formula: "idle_ratio = t_wait_for_batch ÷ t_step",
      trend: "越接近 0 算力利用率越高（健康 < 20%）。",
      action: "≥ 20%（尤其 ≥ 50%）说明推理侧产能不足，应把部分训练卡划给推理侧或提高采样并发。",
    },

    // =========================================================================
    // 6. Performance (耗时、吞吐与长尾木桶)
    // =========================================================================
    "time/step": {
      label: "step time",
      terms: "step time = 单步端到端总耗时（对应原始 key time/total）",
      plain: "完成一整步 RL（采样生成 + 判分 + 训练反传 + 权重同步）总共花了多少秒。",
      formula: "time/total ≈ time/sampling + time/do_train_step_and_get_sampling_client",
      trend: "随模型回答变精简，单步总耗时通常会明显缩短（如从 380s 降到 200s）。",
      action: "耗时突增时看下一张 phase time (smpl/train)，立刻定位慢在推理还是训练。",
    },
    "time/total": { alias: "time/step" },
    "time/sampling": {
      label: "phase time (smpl/train)",
      terms: "smpl (sampling) = 推理采样耗时；train (train_step / do_train_step[_streaming]_and_get_sampling_client) = 训练+权重同步耗时",
      plain: "把每步耗时一刀切成两半：一眼看清时间主要花在 SGLang 采样生成，还是 Megatron 训练更新。",
      formula: "sample = time/sampling\ntrain  = time/do_train_step_and_get_sampling_client（流式模式下为 time/do_train_step_streaming_and_get_sampling_client）",
      trend: "长推理数学 RL 通常采样占 75%–85%、训练占 15%–25%。",
      action: "哪边占大头就优先优化哪边（采样慢 → 增推理卡/并发；训练慢 → 查激活重算/通信/动态 batch）。",
    },
    "time/train_step": { alias: "time/sampling" },
    "time/do_train_step_and_get_sampling_client": { alias: "time/sampling" },
    "time/do_train_step_streaming_and_get_sampling_client": { alias: "time/sampling" },
    "perf/tokens_per_sec": {
      label: "throughput (tok/s)",
      terms: "tok/s = tokens per second（每秒处理词数）；total = 含题干总词速；action = 仅模型生成词速",
      plain: "整套 RL 系统的端到端综合吞吐速度。",
      formula: "total  = batch/total_tokens ÷ time/total\naction = batch/action_tokens ÷ time/total",
      trend: "平稳或随推理变短/并发更满而小幅上升。",
      action: "骤降时联查 smpl vs train tok/s 和 slow-rollout straggler 定位瓶颈。",
    },
    "perf/action_tokens_per_sec": { alias: "perf/tokens_per_sec" },
    "perf/sample_tokens_per_sec": {
      label: "smpl vs train tok/s",
      terms: "smpl = 推理采样阶段独立吞吐；train = 训练阶段独立吞吐",
      plain: "把推理引擎和训练引擎的真实速度拆开看，定位掉速到底发生在哪一侧。",
      formula: "sample = batch/action_tokens ÷ time/sampling\ntrain  = batch/total_tokens ÷ time/do_train_step_and_get_sampling_client",
      trend: "训练吞吐通常远高于自回归采样吞吐（如 11,000 vs 2,000 tok/s）。",
      action: "单侧掉速就专查对应引擎（SGLang 队列/KV-Cache vs Megatron 通信/显存）。",
    },
    "perf/train_tokens_per_sec": { alias: "perf/sample_tokens_per_sec" },
    "time/sampling_straggler_ratio": {
      label: "slow-rollout straggler",
      terms: "straggler = 掉队者/拖后腿的最慢那一组；ratio = 最慢 ÷ 平均",
      plain: "同步采样的木桶短板系数：全批所有组都在等最慢那 1 组长回复写完，造成多少空等浪费。",
      formula: "straggler_ratio = time/sampling_time_max ÷ time/sampling_time_mean ≥ 1.0",
      trend: "越接近 1.0 越整齐；长推理任务常见 1.3 ~ 1.8。",
      action: "≥ 2.0 说明少数超长/复读轨迹严重拖垮 GPU 利用率，可排查截断上限、路由均衡或改用异步流水线。",
    },
    "perf/mfu": {
      label: "MFU",
      terms: "MFU = Model FLOPs Utilization（模型算力利用率）",
      plain: "训练实际有效算力占 GPU 硬件理论峰值算力的百分比。",
      formula: "MFU = 实际有效模型 FLOPs/s ÷ GPU 理论峰值 FLOPs/s",
      trend: "稠密模型训练常见 30% ~ 55%；越高说明硬件吃得越满。",
      action: "过低时排查通信气泡、小 batch 填充不足或激活重算开销。",
    },
    "perf/mfu_6dn": { alias: "perf/mfu" },
    "time/wait_for_batch": {
      label: "wait for batch / policy",
      terms: "wait_for_batch = 训练器等下一批数据的阻塞秒数；wait_for_policy = 采样端等新权重的阻塞秒数",
      plain: "流水线里训练侧和采样侧互相干等的时间。",
      formula: "单步内阻塞等待队列/权重同步的墙钟秒数",
      trend: "越接近 0 说明推训节奏匹配得越好。",
      action: "哪边等待时间长，就把更多 GPU 调配给另一侧。",
    },
    "time/wait_for_policy": { alias: "time/wait_for_batch" },

    // =========================================================================
    // 7. Tier 2: Standalone Secondary Keys (for 100% Metrics Tab Coverage)
    // =========================================================================
    "adv/mean": {
      label: "adv mean",
      terms: "adv = Advantage（优势值）；mean = 全部回复词均值",
      plain: "全批生成词上的平均优势值。",
      formula: "mean(A_i)（在全部回复词 mask > 0 上）",
      trend: "GRPO 按轨迹中心化后均分是 0，但按词平均时若错题比对题长，adv/mean 会略偏负（如 −0.01 ~ −0.05），属正常现象。",
      action: "若持续大幅偏正或偏负，检查奖励中心化逻辑或严重长度偏置。",
    },
    "adv/abs_mean": {
      label: "adv |mean|",
      terms: "abs_mean = 优势绝对值的均值",
      plain: "不管正负，看平均每个回复词分到的奖惩力度大小。",
      formula: "mean(|A_i|)（mask > 0）",
      trend: "0/1 二值任务通常在 0.05 ~ 0.25 间随混合组占比波动。",
      action: "跌近 0 说明大部分样本零梯度。",
    },
    "adv/min": {
      label: "adv min / max",
      terms: "min / max = 本步单词优势值的最小/最大极值",
      plain: "本步中挨罚最重（min）和受奖最高（max）的极端优势值。",
      formula: "min(A_i) / max(A_i)（8 条一组二值打分时理论极值为 ±7/8 = ±0.875）",
      trend: "用于检查是否出现异常极大奖励值导致梯度尖峰。",
      action: "若连续奖励任务里极值飙到几十以上，建议做组内 std 归一化或 advantage 截断。",
    },
    "adv/max": { alias: "adv/min" },
    "batch/num_datums": {
      label: "batch datums",
      terms: "datum = data 的单数形式，代表 1 条送进训练器的独立样本单元（单轮即 1 条问答轨迹）",
      plain: "这一步真正送进训练器的样本条数（如 16 题 × 8 条 = 128）。",
      formula: "len(data_D)",
      trend: "同步训练下应等于 groups_per_batch × group_size（开启过滤全对/全错组后会动态变小）。",
      action: "若突然骤降为 0 或极小，说明整批采样报错或全部被过滤。",
    },
    "batch/total_tokens": {
      label: "batch total tokens",
      terms: "total_tokens = 本步送进训练器的全部序列总词数（Prompt + 回复，已右移 1 位）",
      plain: "本步训练器实际处理的总 token 规模。",
      formula: "∑ datum.model_input.length",
      trend: "直接决定单步训练显存占用和 sum-loss 下的原生梯度大小。",
      action: "异常飙升时警惕 OOM 或超长回复失控。",
    },
    "batch/action_token_frac": {
      label: "trained token share",
      terms: "mask (batch/action_token_frac) = 训练张量中实际 loss mask > 0 的词占总输入词数的真实比例；raw (env/all/loss_mask_ratio) = 轨迹侧 ac ÷ (ac + ob) 估算值",
      plain: "精确核对真正参与反向传播算 loss 的助手回复词占训练器总输入 token 数的比例，用于防止 Prompt 未被掩码或回复被误掩。",
      formula: "• mask (batch/action_token_frac) = batch/action_tokens ÷ batch/total_tokens = ∑ I[mask_i > 0] ÷ ∑ model_input.length\n• raw  (env/all/loss_mask_ratio) = total_ac_tokens ÷ (total_ac_tokens + total_ob_tokens)",
      trend: "正常区间依赖题干与回复长度比（默认参考区间 0.05 ~ 0.95，极端 < 0.01 或 > 0.99 告警）；短题干配超长 CoT 数学题常在 0.94 ~ 0.98。单轮下 mask 与 raw 几乎重合，多轮或有额外掩码时以 mask 为准。",
      action: "若 mask 跌近 0（回复全被掩掉）、逼近 1.0（Prompt 未被掩掉）或与 raw 出现非预期大偏离，立刻检查数据拼装与 loss mask 逻辑。",
    },
    "env/all/reward/total": {
      label: "mean reward",
      terms: "env/all = 全环境汇总；reward/total = 全部轨迹的总奖励均值",
      plain: "模型在当前步全部采样回答上的平均得分（二值判分下即准确率）。",
      formula: "mean(R_ep)（对全部 M 条轨迹求均值）",
      trend: "健康 RL 应稳步爬升后进入平台期。",
      action: "不涨或下跌时联查 group outcome mix、entropy 和 engine KL (substep 0)。",
    },
    "env/all/correct": {
      label: "env correct rate",
      terms: "correct = 环境客观判对率",
      plain: "环境判分器直接给出的做对比例（纯 0/1 奖励下与 reward/total 相等；含格式分/部分分时两者可拆开对比）。",
      formula: "mean(每条轨迹的 env correct 标记)",
      trend: "应与 reward/total 同步上升。",
      action: "若 reward 涨但 correct 不涨，说明模型只在刷格式分/辅助分（Reward Hacking）。",
    },
    "env/all/ob_tokens_per_turn": {
      label: "prompt / obs tokens",
      terms: "ob = observation（环境喂给模型的输入词，单轮即题干 Prompt，多轮含工具返回）",
      plain: "每轮对话喂给模型的输入上下文平均长度。",
      formula: "env/all/total_ob_tokens ÷ env/all/total_turns",
      trend: "单轮题库下应围绕题干平均长度平稳波动（如 ~100 词）。",
      action: "多轮下若一路暴涨，说明工具返回了过多冗余日志挤占上下文。",
    },
    "env/all/ac_tokens_per_turn": {
      label: "response tokens / turn",
      terms: "ac = action（模型自己生成的回复词）；per_turn = 每轮均值",
      plain: "模型平均每一轮写多少个词（单轮任务下等于每条回答的平均长度）。",
      formula: "env/all/total_ac_tokens ÷ env/all/total_turns",
      trend: "思考型模型初期常贴近上限（如 4000），健康 RL 会自然压缩废话到高效区间。",
      action: "若长期贴死 max_tokens 说明预算偏紧或复读；若掉到极短且 reward 下跌说明过度压缩。",
    },
    "env/all/total_ac_tokens": {
      label: "total response tokens",
      terms: "total_ac_tokens = 本步全部轨迹生成的回复词总和（同 batch/action_tokens）",
      plain: "这一步推理引擎总共吐出了多少个回复词。",
      formula: "∑_{ep, turn} |action_tokens|",
      trend: "决定采样阶段的总计算量与耗时。",
      action: "结合 perf/sample_tokens_per_sec 看吞吐变化。",
    },
    "env/all/total_ob_tokens": {
      label: "total prompt / obs tokens",
      terms: "total_ob_tokens = 本步各轮输入题干/观测词的总和",
      plain: "这一步喂给模型的全部输入 token 总量。",
      formula: "∑_{ep, turn} |observation_tokens|",
      trend: "单轮下基本恒定，多轮下随交互轮数累加。",
      action: "异常暴增时检查 Prompt 模板或工具输出截断。",
    },
    "env/all/total_episodes": {
      label: "total episodes",
      terms: "episode = 1 条完整作答轨迹",
      plain: "本步完成采样的完整轨迹总数（如 16 题 × 8 条 = 128）。",
      formula: "M = 本步所有轨迹组中的轨迹总数",
      trend: "同步训练下通常为固定常数。",
      action: "若少于预期，排查超时或环境异常丢弃。",
    },
    "env/all/total_turns": {
      label: "total turns",
      terms: "turn = 模型与环境的一轮交互（单轮问答为 1，多轮 Agent 可 > 1）",
      plain: "本步所有轨迹累计的交互总轮次。",
      formula: "∑_{ep} len(traj.transitions)",
      trend: "单轮任务下恒等于 total_episodes。",
      action: "多轮任务中观察轮数是否异常膨胀。",
    },
    "env/all/turns_per_episode": {
      label: "mean turns / episode",
      terms: "turns_per_episode = 平均每条轨迹交互几轮",
      plain: "模型平均要和环境/工具来回互动几次才完成一道题。",
      formula: "total_turns ÷ total_episodes",
      trend: "单轮数学题恒为 1.0；多轮 Agent 看是否学会用更少步数解决问题。",
      action: "若顶死最大轮数限制，说明 Agent 在原地打转无法结束。",
    },
    "is/log_ratio_std": {
      label: "log-prob gap std",
      terms: "log_ratio = Δ = ln p_train − ln p_sample；std = 标准差",
      plain: "全批所有词的训推对数概率差的离散程度（数值上约等于 √(2 × KL_v2)）。",
      formula: "std_pop(Δ_i)（未截断）",
      trend: "越小越整齐（健康常 < 0.1）。",
      action: "持续升高说明整体训推波动放大，联查 KL_v2 与 ESS。",
    },
    "is/log_ppl_abs_diff": {
      label: "seq |Δln PPL|",
      terms: "log_ppl = ln(困惑度) = NLL；abs_diff = 绝对差",
      plain: "每条回答单独算一次训练端与采样端“平均惊讶度”的绝对差，再对全部回答取平均（不会跨句子正负抵消）。",
      formula: "mean_j(|−mean_{t∈j}(Δ_{j,t})|) = mean_j(|train_nll_j − sample_nll_j|)",
      trend: "理想接近 0（同步健康常 < 0.01）。",
      action: "持续走高说明逐句置信度已明显失步。",
    },
    "is/tim_substep0_ess_ratio": {
      label: "substep-0 ESS ratio",
      terms: "TIM = 训推不一致；substep0 = 权重未更新的第 1 份数据；ESS = token 粒度有效样本占比",
      plain: "纯粹在权重尚未更新的 substep 0 上按 action token 粒度算出的有效样本比例——剔除 PPO 更新干扰后，检查是否有极少数词的 r_i 因引擎对齐问题暴涨并撑爆分母 ∑ r_i²。",
      formula: "ESS_0 / N_0 = (∑_{i∈s0} r_i)² ÷ (N_0 × ∑_{i∈s0} r_i²)",
      trend: "健康应紧贴 1.0（> 0.95）。",
      action: "若此值就跌破 0.8，说明纯推理/训练引擎数值已经严重对不上，必查同步或精度 Bug。",
    },
    "is/tim_substep0_ratio_max": {
      label: "substep-0 max ratio",
      terms: "tim_substep0 = 纯引擎对齐时刻；ratio_max = 最大概率倍数 max(p_train / p_sample)",
      plain: "权重还没改时，全批正向偏差最大的那 1 颗词概率差了多少倍（专抓正向引擎 Bug）。",
      formula: "max_{i∈substep 0} exp(clamp(Δ_i, −20, 20))",
      trend: "通常在 1.1 ~ 5.0 之间。",
      action: "若未更新权重时正向倍数就飙到几十上百倍，重点排查权重同步、KV-Cache 或模板 Bug。",
    },
    "optim/seq_is_geo_std": {
      label: "seq geo-IS std",
      terms: "seq = 序列级；geo-IS = 整条序列上词比率的几何平均 s_j；std = 标准差",
      plain: "衡量不同回答之间，整句级别概率偏离倍数的波动幅度（GSPO 监控项）。",
      formula: "s_j = exp(clamp(mean_{t∈j}(Δ_{j,t}), −20, 20))\nseq_is_geo_std = std_pop(s_j)",
      trend: "理想极小（如 1e-4 ~ 1e-2）。",
      action: "持续放大说明部分回答整体已明显偏离采样策略。",
    },
    "optim/seq_is_geo_max_dev": {
      label: "seq geo-IS max dev",
      terms: "max_dev = max deviation（偏离理想值 1.0 的最大绝对幅度）",
      plain: "全批回答里，整句几何平均比率离 1.0 最远的那一条偏了多少。",
      formula: "max_j |s_j − 1.0|",
      trend: "健康同步 RL 常在 1e-3 ~ 2e-2。",
      action: "若飙升到 > 0.1 说明出现整句严重 off-policy 异常轨迹。",
    },
    "progress/batch": {
      label: "batch index",
      terms: "progress = 训练进度；batch = 0-based 批次序号",
      plain: "当前正在执行的第几步训练批次（从 0 开始计数）。",
      formula: "i_batch ∈ [0, max_steps − 1]",
      trend: "每步线性 +1。",
      action: "若停滞不涨，检查训练日志是否卡死在采样或存档。",
    },
    "progress/done_frac": {
      label: "completion progress",
      terms: "done_frac = 已完成步数占计划总步数的比例",
      plain: "本次训练计划总体完成了百分之多少（如 0.465 = 46.5%）。",
      formula: "(i_batch + 1) ÷ num_batches",
      trend: "从 0 线性走到 1.0。",
      action: "用于估算剩余训练时长。",
    },
    "time/prepare_minibatch": {
      label: "prepare minibatch time",
      terms: "prepare_minibatch = 算优势 + 拼训练数据（+ 可选底座 KL）的阶段耗时",
      plain: "把采样回来的文本整理成训练器能吃的张量数据包花了多少秒。",
      formula: "墙钟耗时（秒）",
      trend: "通常不到 1 秒（若开了底座 KL 则会增加）。",
      action: "耗时暴涨时检查是否误开每步底座 KL 或 CPU 分词卡顿。",
    },
    "time/assemble_training_data": {
      label: "assemble data time",
      terms: "assemble_training_data = 把轨迹和优势拼装成 Datum 对象的耗时",
      plain: "CPU 侧组装训练样本张量与 mask 的纯开销（通常 ~0.2s）。",
      formula: "墙钟耗时（秒）",
      trend: "应保持在毫秒到 1 秒内。",
      action: "若突增检查 CPU 过载或内存交换。",
    },
    "time/_compute_substep0_tim_metrics": {
      label: "substep-0 TIM calc time",
      terms: "计算纯 substep-0 引擎对齐指标的 CPU/张量统计开销",
      plain: "统计 substep-0 TIM 诊断指标本身花了多少秒（极轻量，常 ~0.03s）。",
      formula: "墙钟耗时（秒）",
      trend: "几乎可忽略（< 0.1s）。",
      action: "仅作性能监控，一般无需干预。",
    },
    "time/compute_full_batch_metrics_and_get_sampling_client": {
      label: "post-step metrics & sync",
      terms: "步末全批指标统计 + 权重同步刷新采样句柄总耗时",
      plain: "反向传播更新完权重后，汇总全批指标并把新权重同步给推理侧一共花了多少秒。",
      formula: "墙钟耗时（秒）",
      trend: "正常同步约 0.3 ~ 2 秒（到达 save_every 持久化存档步会略长）。",
      action: "若大幅飙升，排查是否开了每步 compute_post_kl 或权重同步通信阻塞。",
    },
    "time/compute_kl_sample_train": {
      label: "IS & KL metrics time",
      terms: "汇总计算全套 TIM / IS / 熵 / 裁剪指标的开销",
      plain: "在 CPU 上算完几十个 KL/IS/熵统计量花了多少秒（正常 < 0.1s）。",
      formula: "墙钟耗时（秒）",
      trend: "极轻量，几乎不拖慢训练。",
      action: "无需干预。",
    },
    "time/save_checkpoint": {
      label: "weight sync / ckpt trigger",
      terms: "save_checkpoint = 触发权重快照/同步的主线程耗时",
      plain: "把新权重发给推理引擎（或触发存档）时卡住主线程的时间（通常 ~0.3s）。",
      formula: "墙钟耗时（秒）",
      trend: "平时亚秒级，整点落盘步会略高。",
      action: "若平时也几十秒，排查 NVMe/NFS 磁盘 I/O 或网络卡顿。",
    },
    "time/save_checkpoint_and_get_sampling_client": { alias: "time/save_checkpoint" },
    "time/save_checkpoint_async": {
      label: "async checkpoint I/O",
      terms: "save_checkpoint_async = 整点持久化权重与优化器状态写盘耗时",
      plain: "每到 save_every 步保存 50GB+ 完整 Megatron 断点到磁盘的时间。",
      formula: "写盘总耗时（秒，仅在整点存档步出现）",
      trend: "53GB 级 Full-FT 断点写 NVMe 约几十到一百多秒。",
      caveat: "看到 100 多秒别慌！平时训练步只触发 0.3s 内存权重同步，只有每 25 步整点落盘时才写盘。",
      action: "若写盘超过 5 分钟，检查是否错把 checkpoint 写到了慢速共享 NFS 而非本地 NVMe。",
    },

    // =========================================================================
    // 8. SFT / Pretrain / Inference Fleet Keys (Native Prime-RL compatibility)
    // =========================================================================
    "loss/mean": {
      label: "loss",
      terms: "SFT / 预训练单步平均交叉熵损失",
      plain: "模型预测下一个词的平均交叉熵损失，越低说明拟合得越好。",
      formula: "mean(−ln p(y_t | y_<t))",
      trend: "应平滑单调下降并逐渐收敛。",
      action: "出现尖峰或 NaN 时降 lr、检查数据脏样本。",
    },
    "loss/perplexity": {
      label: "perplexity",
      terms: "perplexity (PPL) = 困惑度 = exp(loss)",
      plain: "模型写下一个词时平均在几个等概率候选中犹豫（越接近 1 越笃定）。",
      formula: "PPL = exp(loss/mean)",
      trend: "随训练单调下降。",
      action: "同 loss/mean。",
    },
    "loss/nan_count": {
      label: "NaN count",
      terms: "NaN = Not a Number（数值溢出损坏）",
      plain: "本步出现非有限（NaN / Inf）loss 的次数。",
      formula: "count(!isfinite(loss))",
      trend: "理想严格为 0。",
      action: "一旦 > 0 立刻查 max |logit|、grad_norm 与 lr。",
    },
    "val/loss": {
      label: "val loss",
      terms: "val = validation（验证集）",
      plain: "模型在未参与训练的验证集上的平均交叉熵损失。",
      formula: "mean_val(−ln p(y_t | y_<t))",
      trend: "正常应随训练下降；若训练 loss 继续降但 val loss 反弹，说明开始过拟合。",
      action: "出现反弹时考虑早停、加正则或换更多样数据。",
    },
    "val/perplexity": {
      label: "val perplexity",
      terms: "验证集困惑度 = exp(val/loss)",
      plain: "模型在未见验证集上的困惑度（越低越好）。",
      formula: "exp(val/loss)",
      trend: "应随训练下降。",
      action: "反弹代表过拟合。",
    },
    "progress/epoch": {
      label: "epoch",
      terms: "epoch = 完整遍历一遍训练集为 1 个 epoch",
      plain: "目前已刷完几轮完整数据集。",
      formula: "已消费样本数 ÷ 数据集总样本数",
      trend: "线性上升。",
      action: "多轮重复刷同一数据集时留意过拟合。",
    },
    "progress/num_samples": {
      label: "total samples",
      terms: "累计参与训练的总样本条数",
      plain: "从训练开始至今一共练过多少条样本。",
      formula: "∑ batch_samples",
      trend: "线性上升。",
      action: "用于横向对齐不同 batch size 实验的样本效率。",
    },
    "progress/num_tokens": {
      label: "total tokens",
      terms: "累计参与训练的总 token 数",
      plain: "从训练开始至今一共消耗了多少个训练 token。",
      formula: "∑ batch_tokens",
      trend: "线性上升。",
      action: "用于对比不同长度分布实验的真实算力投入。",
    },
    "perf/throughput": {
      label: "throughput",
      terms: "训练端处理速率（tokens/s）",
      plain: "训练器每秒处理的总 token 数。",
      formula: "batch_tokens ÷ t_train",
      trend: "应保持稳定高位。",
      action: "骤降时查通信、显存碎片或负载不均。",
    },
    "perf/peak_memory": {
      label: "peak memory",
      terms: "训练器各 GPU 卡上的峰值显存占用（单位 GiB，取跨卡最大值）",
      plain: "全集群训练卡中吃显存最狠的那张卡到了多少 GiB，用来评估离 OOM 还有多少安全余量。",
      formula: "max_rank(torch.cuda.max_memory_allocated) ÷ 1024³（GiB）",
      trend: "动态 batch 下会有小幅波动，应稳在显存上限 85% 以下。",
      action: "逼近显存上限时调小 max_tokens_per_gpu 或开启更细粒度激活重算。",
    },
    "perf/non_torch_memory": {
      label: "non-torch memory",
      terms: "PyTorch 分配器之外的 GPU 显存占用（单位 GiB，如 CUDA 上下文、NCCL 通信缓冲区与推理侧共享缓冲）",
      plain: "除 PyTorch 张量显存外额外占用的显存大小（GiB），用于定位总显存吃紧但 PyTorch 统计偏低时的隐性显存开销。",
      formula: "(GPU 总已用显存 − torch.cuda.memory_reserved) ÷ 1024³（GiB）",
      trend: "初始化完成后通常应保持平稳。",
      action: "若持续增长，排查 NCCL 缓冲泄漏、CUDA Graph 重复捕获或第三方库未释放显存。",
    },
    "time/forward_backward": {
      label: "forward / backward",
      terms: "单步前向传播与反向求导耗时",
      plain: "纯模型计算前反向梯度花了多少秒。",
      formula: "墙钟耗时（秒）",
      trend: "随 batch token 数线性变化。",
      action: "异常偏慢时检查序列打包效率与重算配置。",
    },
    "time/save_ckpt": { alias: "time/save_checkpoint" },
    "inference/agg/kv_cache_usage_perc/mean": {
      label: "KV cache usage",
      terms: "KV-Cache = 推理时缓存历史词注意力的显存池；perc = 使用率（mean / min / max 跨推理引擎）",
      plain: "推理集群显存缓存池有多满——快满时会触发请求排队甚至抢占重算。",
      formula: "已用 KV-Cache 块 ÷ 总 KV-Cache 块",
      trend: "理想 50% ~ 85%；超过 95% 易引发抢占抖动。",
      action: "长期逼近 100% 时降低并发或调高 mem_fraction_static。",
    },
    "inference/agg/num_preemptions_total:rate/sum": {
      label: "preemptions",
      terms: "preemption = 因 KV-Cache 不足被迫踢出重算的请求抢占次数/秒",
      plain: "推理引擎每秒被迫“踢掉半成品请求稍后重算”的频率。",
      formula: "每秒触发抢占的总次数（sum）与最忙单卡（max）",
      trend: "理想严格为 0。",
      action: "一旦 > 0 说明推理显存打爆了，立刻降 max_running_requests 并发度。",
    },
    "inference/agg/num_requests_running/mean": {
      label: "running requests",
      terms: "每个推理引擎当前并行生成中的请求数（mean / min / max）",
      plain: "推理卡当前同时在写多少条回答。",
      formula: "各引擎并发执行请求数统计",
      trend: "min 与 max 差距过大说明路由器负载均衡失衡。",
      action: "结合 waiting requests 判断吞吐瓶颈。",
    },
    "inference/agg/num_requests_waiting/mean": {
      label: "waiting requests",
      terms: "在推理引擎门口排队的请求数",
      plain: "因为推理卡满负荷而在队列里干等的请求数量。",
      formula: "各引擎等待队列长度统计",
      trend: "长期 > 0 说明推理算力饱和。",
      action: "结合 KV cache usage 判断是加卡还是调并发。",
    },
    "inference/agg/prefix_cache_hit_rate/pooled": {
      label: "prefix cache hit rate",
      terms: "prefix cache (Radix Cache) = 相同题干/前缀免重复算的缓存命中率",
      plain: "同一道题采样 8 条时，公共题干有多少比例直接命中缓存省掉了重复计算。",
      formula: "命中缓存的 prompt tokens ÷ 总 prompt tokens",
      trend: "开启 Radix Cache 且同题多采样时常 > 70%（确定性模式若关闭 radix cache 则为 0）。",
      action: "若开了缓存但命中率极低，检查路由策略是否把同题打散到了不同引擎。",
    },
    "inference/agg/generation_tokens_total:rate/sum": {
      label: "generation tok/s",
      terms: "全推理集群每秒生成的回复词总速率（decode 吞吐）",
      plain: "所有推理 GPU 合起来每秒吐出多少个回复 token。",
      formula: "全引擎 Δgeneration_tokens ÷ Δt",
      trend: "越高代表采样越快。",
      action: "骤降时查抢占、长尾序列或个别慢卡。",
    },
    "inference/agg/prompt_tokens_total:rate/sum": {
      label: "prompt tok/s",
      terms: "全推理集群每秒处理的输入词总速率（prefill 吞吐）",
      plain: "所有推理 GPU 合起来每秒读入多少个输入 token。",
      formula: "全引擎 Δprompt_tokens ÷ Δt",
      trend: "多轮长上下文任务里 prefill 吞吐尤为关键。",
      action: "过低时排查 chunked prefill 配置与缓存命中率。",
    },
    "dispatcher/inflight/train": {
      label: "inflight rollouts",
      terms: "dispatcher = 调度器；inflight = 正在飞行/生成中的轨迹数",
      plain: "当前系统里同时在跑的训练/评测轨迹数量，对比最大并发上限。",
      formula: "当前活跃 rollout 数量",
      trend: "应平稳贴近设定并发度。",
      action: "远低于上限说明上游发题慢或环境阻塞。",
    },
    "dispatcher/inflight/eval": { alias: "dispatcher/inflight/train" },
    "concurrency/max_inflight": {
      label: "max inflight limit",
      terms: "concurrency = 并发度上限；max_inflight = 系统允许同时在途的最大轨迹数",
      plain: "调度器设定的最大并行生成配额天花板，用于和当前 inflight 曲线对比看是否打满。",
      formula: "系统配置的最大并发轨迹数上限",
      trend: "静态配置一般为水平参考线。",
      action: "若 inflight 长期远低于此线，排查环境阻塞或发题瓶颈。",
    },
    "max_vio/max": { alias: "max_vio/mean" },
    "grad_norm": { alias: "optim/grad_norm" },
    "inference/agg/kv_cache_usage_perc/min": { alias: "inference/agg/kv_cache_usage_perc/mean" },
    "inference/agg/kv_cache_usage_perc/max": { alias: "inference/agg/kv_cache_usage_perc/mean" },
    "inference/agg/num_preemptions_total:rate/max": { alias: "inference/agg/num_preemptions_total:rate/sum" },
    "inference/agg/num_requests_running/min": { alias: "inference/agg/num_requests_running/mean" },
    "inference/agg/num_requests_running/max": { alias: "inference/agg/num_requests_running/mean" },
    "inference/agg/num_requests_waiting/min": { alias: "inference/agg/num_requests_waiting/mean" },
    "inference/agg/num_requests_waiting/max": { alias: "inference/agg/num_requests_waiting/mean" },
    "inference/agg/prefix_cache_hit_rate/min": { alias: "inference/agg/prefix_cache_hit_rate/pooled" },
  };

  // ===========================================================================
  // Tier 3 Pattern & Suffix Composers (Dynamic coverage for all quantiles,
  // ratios, eval/train scoped keys, and profiler spans)
  // ===========================================================================
  const STAT_SUFFIX_DESC = {
    min: { name: "最小值 (min)", desc: "全批样本中的最低值" },
    mean: { name: "均值 (mean)", desc: "全批样本的算术平均" },
    p50: { name: "中位数 (p50)", desc: "50% 样本低于此值，比均值更抗极端值干扰" },
    p90: { name: "90 分位 (p90)", desc: "90% 样本低于此值，专看尾部较长/较高那 10%" },
    p99: { name: "99 分位 (p99)", desc: "99% 样本低于此值，专抓最极端 1% 长尾" },
    max: { name: "最大值 (max)", desc: "全批样本中的最高极值" },
    std: { name: "标准差 (std)", desc: "衡量样本间离散波动大小（越大越参差不齐）" },
  };

  const PROFILER_SPANS = {
    policy_sample: {
      title: "单条采样生成耗时",
      what: "调用 SGLang 推理引擎为单条轨迹生成一次回复的耗时",
    },
    do_group_rollout_and_filter_constant_reward: {
      title: "单组采样+过滤耗时",
      what: "完成一道题整组（如 8 条）采样并检查是否全对/全错的耗时",
    },
    env_initial_observation: {
      title: "环境初始化读题耗时",
      what: "重置环境并准备首轮题目观测（Prompt）的耗时",
    },
    env_step: {
      title: "环境执行与判分耗时",
      what: "环境接收模型回复、提取 \\boxed{} 并做 SymPy/规则判分的耗时",
    },
    compute_group_rewards: {
      title: "组内奖励汇总耗时",
      what: "汇总单组内全部轨迹得分并计算相对优势的耗时",
    },
  };

  const PROFILER_AGG_DESC = {
    count: {
      tag: "调用次数 (:count)",
      plain: "本步内该函数一共被调用了多少次（如 128 条轨迹或 16 个题组）。",
      formula: "count = 本步调用总次数",
    },
    mean: {
      tag: "单次平均耗时 (:mean)",
      plain: "每次调用平均花了几秒，最适合用来衡量单次执行效率。",
      formula: "mean = ∑ t_k ÷ count（秒）",
    },
    max: {
      tag: "最慢单次耗时 (:max)",
      plain: "本步最慢那 1 次调用花了多少秒（同步下直接决定木桶短板！）。",
      formula: "max = max_k(t_k)（秒）",
    },
    total: {
      tag: "并发累加总耗时 (:total)",
      plain: "把本步所有并发调用的耗时加在一起的总和。",
      formula: "total = ∑ t_k（秒，并发累加值）",
      caveat: "这是几十/上百条并发任务累加的“人天总数”（可能高达上万秒），不是真实墙钟等待时间！真实耗时请看 :max 或 time/total。",
    },
  };

  function resolveEntry(raw) {
    if (!raw) return null;
    if (raw.alias) return ENTRIES[raw.alias] ?? null;
    return raw;
  }

  function describeMetricKey(key) {
    if (!key) return null;

    // Tier 1 & Tier 2: exact lookup (with alias support)
    const exact = resolveEntry(ENTRIES[key]);
    if (exact) return { ...exact, agent: null };

    // Regex patterns for scoped train/eval/val metrics
    let m;
    if ((m = key.match(/\/effective\/([^/]+)\/reward\/mean$/))) {
      return {
        label: "mean reward",
        agent: m[1],
        terms: "effective = 剔除环境报错的有效样本；reward/mean = 平均得分",
        plain: "有效样本（无报错）的平均奖励，最直接衡量模型是不是真的在变强。",
        formula: "mean(R_j)（仅统计无报错的有效轨迹）",
        trend: "健康 RL 应稳步爬升后进入平台期。",
        action: "长期平台或下跌时联查 group outcome mix、decision vs base entropy 与 engine KL (substep 0)。",
      };
    }
    if ((m = key.match(/\/all\/([^/]+)\/reward\/mean$/))) {
      return {
        label: "mean reward (all)",
        agent: m[1],
        terms: "all = 含报错样本（报错按 0 分计）；reward/mean = 平均得分",
        plain: "全量样本的平均得分，与 effective mean reward 对比可看出环境/沙箱故障拖累了多少分。",
        formula: "mean(R_j)（报错/超时轨迹计 0 分）",
        trend: "无环境故障时与 effective mean reward 重合。",
        action: "若明显低于 effective 版本，立刻排查沙箱报错或超时日志。",
      };
    }
    if ((m = key.match(/\/all\/([^/]+)\/avg@(\d+)$/))) {
      return {
        label: `avg@${m[2]}`,
        agent: m[1],
        terms: `avg@${m[2]} = 每题采样 ${m[2]} 次的平均得分（报错按 0 计）`,
        plain: `衡量单次抽答的稳定平均水平（每道题独立采 n=${m[2]} 次求均分，再对全题库平均）。`,
        formula: `单题 avg@${m[2]} = (∑ R_i) ÷ ${m[2]}（报错计 0）`,
        trend: "与 pass@k 同步上涨最理想。",
        action: "若训练集涨但评测集 avg@k 不涨，警惕过拟合训练题库。",
      };
    }
    if ((m = key.match(/\/effective\/([^/]+)\/avg@(\d+)$/))) {
      return {
        label: `avg@${m[2]} (effective)`,
        agent: m[1],
        terms: `effective = 剔除环境报错；avg@${m[2]} = 每题采样 ${m[2]} 次的平均得分`,
        plain: "剔除沙箱报错后的稳定单次解题能力均值。",
        formula: `单题 avg@${m[2]} = mean(有效采样得分)`,
        trend: "用于排除环境抖动，看模型真实能力趋势。",
        action: "与 pass@k 对照判断是否只变稳但未拓宽解题上限。",
      };
    }
    if ((m = key.match(/\/(effective|all)\/([^/]+)\/pass@(\d+)$/))) {
      const k = m[3];
      return {
        label: m[1] === "all" ? `pass@${k} (all)` : `pass@${k}`,
        agent: m[2],
        terms: `pass@${k} = 读作 “pass at ${k}”，从每题 n 次采样里任抽 ${k} 次至少答对 1 次的概率`,
        plain: "衡量模型的解题能力天花板——多试几次到底能不能做出来。",
        formula: `设某题共采样 n 次、答对 c 次（n ≥ ${k}）：\npass@${k} = 1 − C(n − c, ${k}) ÷ C(n, ${k})\n（即 1 − 抽 ${k} 次全抽中错题的概率）`,
        trend: "最理想是 avg@k 与 pass@k 同涨；若只有 avg@1 涨而 pass@k 下跌，说明模型只是把原本就会的题写得更稳，没学会新题。",
        action: "pass@k 下滑常伴随 fork20 熵过低，建议减弱收敛强度或增加探索。",
      };
    }
    if ((m = key.match(/\/(effective|all)\/num_turns\/mean$/))) {
      return {
        label: "mean turns",
        agent: null,
        terms: "num_turns = 单条轨迹的交互轮数",
        plain: "平均每道题模型与环境来回交互几轮（单轮数学题恒为 1）。",
        formula: "total_turns ÷ total_episodes",
        trend: "多轮 Agent 任务中观察是否用更少步数达成目标。",
        action: "顶死最大轮数说明 Agent 原地空转。",
      };
    }
    if ((m = key.match(/\/(effective|all)\/num_total_tokens\/mean$/))) {
      return {
        label: "mean tokens",
        agent: null,
        terms: "num_total_tokens = 题干(Prompt) + 模型生成回复的总 token 数",
        plain: "平均每条样本占用的完整上下文长度。",
        formula: "(total_ob_tokens + total_ac_tokens) ÷ total_episodes",
        trend: "长思考模型初期易顶到上下文上限，健康 RL 会逐渐精简冗余思考。",
        action: "逼近 context_length 时需扩大上下文或检查复读。",
      };
    }
    if (/\/effective\/num_branches\/mean$/.test(key)) {
      return {
        label: "mean branches",
        agent: null,
        terms: "branches = 树搜索/前缀分叉的分支数",
        plain: "每条样本展开的平均前缀分支数（普通线性采样无分叉时无数据）。",
        formula: "mean(每条轨迹的前缀分叉数)",
        trend: "仅树状 rollout 模式出现。",
        action: "核对分叉预算配置。",
      };
    }
    if ((m = key.match(/\/effective\/([^/]+)\/is_truncated\/mean$/))) {
      return {
        label: "truncation rate",
        agent: m[1],
        terms: "truncation = 因达到 max_tokens 长度上限而被截断的轨迹占比",
        plain: "回答还没写完就因达到长度上限被系统截断的比例。",
        formula: "占比(stop_reason ∈ {length, max_tokens} 或触发长度截断标记)",
        trend: "思考型模型初期常 80–90%，健康 RL 会降到 < 20%（短回复任务应 < 5%）。",
        action: "持续 ≥ 50% 建议扩大 max_tokens 或去 Traces 按 tokens ↓ 排查看是否死循环。",
      };
    }
    if ((m = key.match(/\/all\/([^/]+)\/is_timeout\/mean$/))) {
      return {
        label: "timeout rate",
        agent: m[1],
        terms: "timeout = 超过单步/沙箱超时上限被迫中止的轨迹占比",
        plain: "因为环境或推理超时而未正常完成的样本比例。",
        formula: "占比(触发 stage timeout 的轨迹)",
        trend: "理想严格为 0（< 1%）。",
        action: "≥ 5% 排查沙箱死锁、代码死循环或推理排队超时。",
      };
    }
    if ((m = key.match(/\/all\/([^/]+)\/has_error\/mean$/))) {
      return {
        label: "error rate",
        agent: m[1],
        terms: "has_error = 采样或环境执行报错的轨迹占比",
        plain: "本步因代码异常、网络断开或沙箱崩溃失败的样本比例。",
        formula: "占比(执行报错的轨迹)",
        trend: "理想严格为 0。",
        action: "一旦 > 0.5% 立刻去 Logs 搜 ERROR 定位环境或接口异常。",
      };
    }
    if (/\/all\/cancelled\/mean$/.test(key)) {
      return {
        label: "cancelled rate",
        agent: null,
        terms: "cancelled = 被流水线主动取消的评测轨迹占比",
        plain: "评测过程中被调度器取消掉的样本比例。",
        formula: "占比(被取消的轨迹)",
        trend: "理想为 0。",
        action: "若偏高，检查评测超时或并发抢占配置。",
      };
    }
    if ((m = key.match(/^val\/([^/]+)\/loss@[^/]+$/))) {
      return {
        label: "val loss",
        agent: m[1],
        terms: "val = 验证集；@seq_len = 评测序列长度",
        plain: `模型在验证集 ${m[1]} 上的平均交叉熵损失（越低越好）。`,
        formula: "mean_val(−ln p(y_t | y_<t))",
        trend: "随训练下降，反弹代表过拟合。",
        action: "反弹时考虑早停或调正则。",
      };
    }
    if ((m = key.match(/^val\/([^/]+)\/bpb@[^/]+$/))) {
      return {
        label: "val bpb",
        agent: m[1],
        terms: "BPB = Bits Per Byte（每 UTF-8 字节比特数，跨词表公平可比的压缩率）",
        plain: `模型对验证集 ${m[1]} 文本的压缩效率，越低说明语言建模越准（不受词表大小影响）。`,
        formula: "BPB = total_nll_nats ÷ (ln 2 × total_utf8_bytes)",
        trend: "随训练单调下降。",
        action: "与 val loss 一同监控过拟合。",
      };
    }

    // Tier 3A: Quantile / distribution families in Metrics tab
    if ((m = key.match(/^env\/all\/ac_tokens\/(min|mean|p50|p90|p99|max)$/))) {
      const s = STAT_SUFFIX_DESC[m[1]];
      return {
        label: `response len · ${m[1]}`,
        agent: null,
        terms: `ac_tokens = 模型回复词数；${s.name}`,
        plain: `单条回答长度分布的${s.name}（${s.desc}）。`,
        formula: `${m[1]}(L_ep)，其中 L_ep 为每条轨迹的回复总词数`,
        trend: "p90 / p99 贴死 max_tokens（如 4096）说明至少 10%/1% 回答撞到长度上限。",
        action: "搭配 trunc 率与 p50 中位数一起判断整体长短分布是否健康。",
      };
    }
    if ((m = key.match(/^env\/all\/reward\/(min|p50|max|std)$/))) {
      const s = STAT_SUFFIX_DESC[m[1]];
      return {
        label: `reward · ${m[1]}`,
        agent: null,
        terms: `reward = 单条轨迹总得分；${s.name}`,
        plain: `本步全批得分分布的${s.name}（${s.desc}）。`,
        formula: `${m[1]}(R_ep)（对全部 M 条轨迹）`,
        trend: "0/1 二值任务下，准确率过 50% 后 p50 中位数会从 0 跳到 1。",
        action: "std 跌近 0 说明全批几乎全对或全错。",
      };
    }
    if ((m = key.match(/^env\/all\/turns\/(p90|max)$/))) {
      const s = STAT_SUFFIX_DESC[m[1]];
      return {
        label: `turns · ${m[1]}`,
        agent: null,
        terms: `turns = 单条轨迹交互轮数；${s.name}`,
        plain: `单条轨迹交互轮数分布的${s.name}（专看长尾多轮卡死）。`,
        formula: `${m[1]}(单条轨迹交互轮数)`,
        trend: "单轮数学题恒为 1.0；多轮 Agent 看 p90 是否顶死最大轮数。",
        action: "多轮顶上限时检查工具报错或停止条件。",
      };
    }
    if ((m = key.match(/^is\/ratio_(mean|std|min|p99|max)$/))) {
      const s = STAT_SUFFIX_DESC[m[1]];
      return {
        label: `IS ratio · ${m[1]}`,
        agent: null,
        terms: `is/ratio = 重要性采样纠偏倍数 r = p_train / p_sample；${s.name}`,
        plain: `全批词级概率倍数 r 的${s.name}（${s.desc}）。理想 r = 1.0，>1 为正向偏高，<1 为负向偏低。`,
        formula: `r_i = exp(clamp(Δ_i, −20, 20))，取 ${m[1]}(r_i)`,
        trend: "ratio_mean 应紧贴 1.0；ratio_max 专抓最危险的正向放大倍数（与负尾 ratio_min ≈ 0 区分开！）。",
        action: "若 ratio_max 持续飙到 > 10~100 说明存在正尾毒丸词，极易炸梯度，建议开启 MIS/TIS 截断。",
      };
    }
    if ((m = key.match(/^time\/sampling_time_(min|mean|max)$/))) {
      const s = STAT_SUFFIX_DESC[m[1]];
      return {
        label: `group sample time · ${m[1]}`,
        agent: null,
        terms: `sampling_time = 单个题组（如 8 条并行）完成采样的秒数；${s.name}`,
        plain: `全批所有题组采样耗时的${s.name}（straggler_ratio 就是用 max ÷ mean 算出来的）。`,
        formula: `${m[1]}_p(第 p 组采样墙钟秒数)`,
        trend: "max 远大于 mean 说明存在极慢长尾组拖慢全批。",
        action: "max 过高时检查是否有超长死循环题或某张推理卡负载过重。",
      };
    }

    // Tier 3B: Profiler spans time/<fn>:{count,mean,max,total}
    if ((m = key.match(/^time\/([^:]+):(count|mean|max|total)$/))) {
      const span = PROFILER_SPANS[m[1]];
      const agg = PROFILER_AGG_DESC[m[2]];
      if (span && agg) {
        return {
          label: `${span.title} · ${m[2]}`,
          agent: null,
          terms: `time/${m[1]} = ${span.title}；${agg.tag}`,
          plain: `${span.what}的${agg.tag}——${agg.plain}`,
          formula: agg.formula,
          trend: m[2] === "max" ? "重点盯单步长尾峰值是否拖慢整体进度。" : "平稳即可，用于细粒度定位性能热点。",
          caveat: agg.caveat || "",
          action: m[1] === "env_step" ? "若 env_step 偏慢，排查 SymPy 符号化简卡死或沙箱阻塞。" : "对比其他阶段耗时定位瓶颈。",
        };
      }
    }

    return null;
  }

  window.describeMetricKey = describeMetricKey;
})();
