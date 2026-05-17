针对llada我们的方法：

请帮我修复 `generate_tidal.py` 文件中的 5 个关键问题。当前 TIDAL 算法的实现存在逻辑冗余（阻碍了 Early Stopping）以及两个导致 Batch 推理崩溃的 Tensor Bug。

请对 `generate_tidal.py` 中的 `generate_tidal()` 函数进行以下重构与修复：

#### 第一部分：移除阻碍 Early Stopping 的冗余逻辑
当前代码中有一些硬编码的 Quota（配额）机制，导致模型在代码任务上无法像 Baseline 一样快速收敛并提前停止。请进行以下清理：

1. **移除 `first_block_quota`（起步限流）**
   * **定位：** 找到 `use_quota_here = (first_block_quota and is_first_block) or all_block_quota` 以及其对应的 `if/else` 分支（INITIAL TRANSFER 阶段）。
   * **修改：** 彻底删除基于 `num_transfer_tokens_init` 的 Quota 逻辑。让所有的 Initial Transfer（无论是第一块还是后续块）直接使用 Baseline 风格的阈值转移，即保留 `else` 分支的逻辑：`x0, ti0 = get_transfer_index(..., None, base_threshold)`。

2. **移除 `quota_fallback`（80% 兜底机制）**
   * **定位：** 找到 `if step >= int(max_steps * 0.8) and mask_blk.sum() > 0:` 这段被称为 `# Safety net: quota-based transfer to guarantee termination` 的代码。
   * **修改：** 彻底删除这个 `if` 及其内部代码。不需要按剩余步数强行摊派 Token，只需保留后续的 `elif` 和 `else` 分支（即让算法纯粹依赖 `dynamic_threshold` 和内置的 `force_mask` 来解锁 Token）。

3. **统一 `max_steps` 上限**
   * **定位：** 找到 `entropy_factor = ...` 和 `max_steps = int(min(block_sz * 2, steps_per_block * 1.5) * entropy_factor)` 的动态上限计算逻辑。
   * **修改：** 取消动态放宽步数的逻辑，将所有 TIDAL 方法的 `max_steps` 统一对齐为：`max_steps = steps_per_block`。

#### 第二部分：修复数值与维度 Bug（严重）
以下 Bug 会导致动态阈值计算变成 `NaN` 或出现极度异常的负数：

4. **修复 `.std()` 引发的 NaN 陷阱（单元素标准差 Bug）**
   * **定位：** 在 `confidence_scaled` 和 `stability_aware` 两个分支中，找到 `conf_std = masked_for_gap.std().item()`。
   * **修改：** 当 `masked_for_gap` 只有 1 个元素时（即只剩最后一个 MASK），无偏标准差会除以 0 导致 NaN。请将其修改为安全调用：
     `conf_std = masked_for_gap.std().item() if masked_for_gap.numel() > 1 else 0.0`

5. **修复 Batch 推理下的 `decoded_ratio` 维度灾难**
   * **定位：** 在 `uzp_v2` 和 `stability_aware` 分支中，找到计算解码率的代码：
     `block_masked_count = mask_blk.sum().item()`
     `block_total = max(mask_blk.size(1), 1)`
   * **修改：** `mask_blk.sum().item()` 会把整个 Batch 的 MASK 数量全部加起来，导致除以单条序列长度 `block_total` 时出现离谱的负数。请将 `block_masked_count` 的计算改为取 Batch 的平均值，例如：
     `block_masked_count = mask_blk.sum().item() / mask_blk.size(0)`
     或者 `block_masked_count = mask_blk.sum(dim=1).float().mean().item()`

请在理解以上 5 点后，直接修改 `generate_tidal.py` 代码。移除不必要的 legacy 参数（如 `first_block_quota`, `all_block_quota`），让 TIDAL 成为一个干净的纯动态阈值算法。

########################
针对 Dream我们的方法：

请帮我修复 `generation_utils_block.py` 文件中关于 Batch 推理时的一个维度计算 Bug。

在当前的 TIDAL 实现中（特别是 `uzp_v2` 和 `stability_aware` 逻辑内），计算 `decoded_ratio` 时对 MASK 数量的求和存在跨 Batch 累加的问题。当 `batch_size > 1` 时，这会导致算出的解码率变成极度异常的负数，彻底破坏动态阈值。

请在 `generation_utils_block.py` 中进行以下修复：

1. **定位所有的 MASK 计数逻辑：**
   全局搜索文件中的 `block_masked_count = mask_index.sum().item()` 以及 `block_masked_count = mask_blk.sum().item()`。

2. **修复 Batch 维度灾难：**
   `sum().item()` 会将整个 Batch 里所有序列的 MASK 数量加总，但分母 `block_total` 只是单条序列的长度。
   请将这几处 `block_masked_count` 的计算修改为**取 Batch 的平均值**。你可以将其修改为除以 Batch Size（即 `x.size(0)`），例如：
   ```python
   # 针对 mask_index 的情况
   block_masked_count = mask_index.sum().item() / x.size(0)
   
   # 针对 mask_blk 的情况
   block_masked_count = mask_blk.sum().item() / x.size(0)
   ```
   或者使用更严谨的张量写法：
   ```python
   block_masked_count = mask_index.sum(dim=1).float().mean().item()
   ```

请帮我把文件中所有涉及 `decoded_ratio` 计算前置的 `block_masked_count` 都按此逻辑修正，确保其在 Batch 推理时也能保持在 `0.0` 到 `1.0` 的合理区间。