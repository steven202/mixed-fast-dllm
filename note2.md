xinsong：训练一个predictor，预测每个token的熵的最低值，如果某个token的熵到达了这个最低值，就说明context充足了，可以decode。

现在的问题是token的一致性，这种一致性是跨越时间的，也就是token的熵的波动。传统训练没办法知道这个，就是熵的波动。关于t的波动的一致性，熵要不断单调递减。

我们首先要追踪那种anchor token，也就是，（注意力最高（attention sink）或者是）熵最大的token。这些token包含有最多的信息。anchor就是信息最大的token，插入之后可以让整体的熵下降最多。

那么这些token有可能是错误的，xinsong：可以每步都决定新的anchor，旧的anchor如果错误，可以被remask掉。anchor是其他token的unmask和remask的基础。

我觉得，可以利用当前解码区域（比如要解码的block）内在的一致性去解决。因为这个anchor本身，可能训练的时候就是错的，或者说，没有被充分训练，导致其的条件熵和信息熵相等，也就是说，有没有条件（context），他的熵都是一样。这种情况下，他邻近的token，或者整个block的token，的信息熵变动，就可以反映这种一致性。
举个例子，比如主语是猫，插入了宾语是狗，这样会让uncertainty，也就是熵，变得更大，因为出现了矛盾。这样不符合熵减的，所以这种情况，只有在remask的时候才可能发生。
之前已经说过，我们希望熵单调递减，但前提是我们选择的anchor是正确的，如果选择了错误的anchor，那下一步就有可能让句子在语义中出现矛盾，例如刚才的incoherence。所以，我们要考虑这种情况下，选出的anchor的熵的worst case，即是熵的上界。我们会用周围的token去quantify这个anchor的一致性（最好再结合时间t）。
这里，如果uncertainty小于epsilon，以及worst case的熵（熵的上界）也是会让熵下降，我们就做unmask或者remask（从一个token变成另一个token）。如果任何一个条件不满足，就保持这个token是mask，或者把这个token变成mask。
这里也可以用minimax算法，但是需要花时间去build tree。为了猜得准，还得训练model，对下一步的anchor进行预测，这样效率就没那么高。但这里的环境概念很微弱，因为环境可以被100%模拟，根本不需要像是和物理环境交互那样，action之后没办法回退。

一开始要解码的block，context是很少的，一开始挑选的是墒最大的token去解码。中间有一个拐点，那之后，就是挑选熵最低的去解码。这个拐点，就是是否有足够的context去解码，也和这个token（相对于当前context）的语义信息有关系。

其实可以训练一个网络，第一步是unmask全部token，剩下的全是remask。但这不就是现在的llada嘛！没有反悔的remask罢了，editing的remask是可以反悔的remask。

上面说的熵都是指整个decoding区域的熵。但其实，对时间t的熵的波动，还有另一种，就是每个token的熵的波动。因为每个forward pass，都是把所有token都解码。不管想不想。这种情况下，remask简直就是免费的，因为对于本来是unmasked token的位置来说，我们可以给另一种可能性（需要这个点位是mask）；另外，对于mask来说，这个unmask也是免费的，每次都要被unmask一次，还要不要重新被mask就不知道了。如果某个token的熵，一直都是下降的（训练的好，不受context干扰），同时这个token的信息熵又很高（含有信息多），那说明这个token很适合当anchor。

训练的不好的token，怎么找出来？比如entropy和confidence都很高。

怎么想办法注入额外的信息，比如IG（information gain），因为训练的不好，导致token只表现出了一部分熵，而我们能知道真实的熵，两个相减，得到的就是训练时候没有训练足够，导致没能让模型学会的信息，我们把这部分信息注入model。我们后来用了内在一致性引导。

如果anchor变了，加上remask，就不能保证熵减：如果步数没有限制，可能永远不会converge和terminate。但是如果用我们的方法，考虑了worst case的情况下，去做remask，就可以保证熵减，从而在不需要设定总步数的情况下，也能converge和terminate。

怎样充分利用，每次可以多生成的这些token，其实可以强制每次只有一半的已解码的token当作context，其他token全部重新remask，remask之后看质量如何。和原本的去比较，最后留下最好的。但这样的问题是，kv cache的refresh可能有问题，毕竟是不同的kv（？），也可能是相同的.
























