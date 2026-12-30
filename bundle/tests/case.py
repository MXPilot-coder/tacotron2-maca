import inspect
import math
from types import SimpleNamespace
import torch
import torch.nn.functional as F

D = torch.float64
ENC = 'encoder.lstm'
ATT = 'decoder.attention_rnn'
DEC = 'decoder.decoder_rnn'
AL = 'decoder.attention_layer.'
LOC = AL + 'location_layer.'


def _fixture(seed):
    p = SimpleNamespace(
        n_symbols=128, symbols_embedding_dim=16,
        encoder_embedding_dim=16, encoder_kernel_size=5,
        encoder_n_convolutions=3, n_mel_channels=80,
        n_frames_per_step=1, decoder_rnn_dim=24,
        attention_rnn_dim=20, attention_dim=16,
        attention_location_n_filters=8,
        attention_location_kernel_size=7, prenet_dim=12,
        postnet_embedding_dim=24, postnet_kernel_size=5,
        postnet_n_convolutions=5, max_decoder_steps=10,
        gate_threshold=0.5, p_attention_dropout=0.1,
        p_decoder_dropout=0.1, inference_prenet_dropout=0.0,
        mask_padding=True, fp16_run=False)
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    w = {}

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=D, device='cpu')

    def zeros(*shape):
        return torch.zeros(*shape, dtype=D, device='cpu')

    def linear(name, ni, no, bias=False):
        k = name + '.linear_layer.'
        w[k+'weight'] = rand(no, ni) * (0.9 / math.sqrt(ni))
        if bias:
            w[k+'bias'] = rand(no) * 0.04

    def conv(name, ni, no, kernel, bias=True):
        k = name + '.conv.'
        w[k+'weight'] = rand(no, ni, kernel) * (0.85 / math.sqrt(ni*kernel))
        if bias:
            w[k+'bias'] = rand(no) * 0.025

    def bank(name, ni, no, kernel):
        conv(name+'.0', ni, no, kernel)
        k = name+'.1.'
        w[k+'weight'] = 1.0 + rand(no)*0.06
        w[k+'bias'] = rand(no)*0.02
        w[k+'running_mean'] = rand(no)*0.025
        w[k+'running_var'] = 0.9 + rand(no).abs()*0.15
        w[k+'num_batches_tracked'] = torch.tensor(0, dtype=torch.long, device='cpu')

    def rnn(name, ni, nh, suffix=''):
        for side, width in [('ih', ni), ('hh', nh)]:
            w[name+'.weight_'+side+suffix] = rand(4*nh, width)*(0.7/math.sqrt(width))
            w[name+'.bias_'+side+suffix] = rand(4*nh)*0.045

    lengths = torch.tensor([9, 15, 6], dtype=torch.long, device='cpu')
    ids = torch.zeros(3, 15, dtype=torch.long, device='cpu')
    bands = [(49, 52), (100, 113), (4, 22)]
    order = torch.randperm(3, generator=g, device='cpu').tolist()
    for b, n in enumerate(lengths.tolist()):
        lo, hi = bands[order[b]]
        ids[b, :n] = torch.randint(lo, hi, (n,), generator=g, device='cpu')

    w['embedding.weight'] = rand(128, 16)*0.24
    w['embedding.weight'][:, 0] = torch.arange(128, dtype=D, device='cpu')*0.01
    for j in range(3):
        k = 'encoder.convolutions.'+str(j)
        bank(k, 16, 16, 5)
        # Preserve one input-dependent feature through the convolution stack.
        w[k+'.0.conv.weight'][0].zero_()
        w[k+'.0.conv.weight'][0, 0, 2] = 1.0
        w[k+'.0.conv.bias'][0] = 0.0
        for key, value in [('weight', 1.0), ('bias', 0.0), ('running_mean', 0.0), ('running_var', 1.0)]:
            w[k+'.1.'+key][0] = value
    rnn(ENC, 16, 8, '_l0')
    rnn(ENC, 16, 8, '_l0_reverse')
    linear('decoder.prenet.layers.0', 80, 12)
    linear('decoder.prenet.layers.1', 12, 12)
    rnn(ATT, 28, 20)
    linear(AL+'query_layer', 20, 16)
    linear(AL+'memory_layer', 16, 16)
    linear(AL+'v', 16, 1)
    conv(LOC+'location_conv', 2, 8, 7, False)
    linear(LOC+'location_dense', 8, 16)
    rnn(DEC, 36, 24)
    linear('decoder.linear_projection', 40, 80, True)
    linear('decoder.gate_layer', 40, 1, True)
    for j in range(5):
        bank('postnet.convolutions.'+str(j), 80 if j == 0 else 24, 80 if j == 4 else 24, 5)

    # The stop gate reads a recurrent unit integrating the actual attention context.
    # All Mel channels and the remaining recurrent units retain seeded dense weights.
    for name, nh, suffix, col, forget in [(ENC, 8, '_l0', 0, -5.0), (DEC, 24, '', 20, math.log(9.0))]:
        rows = [0, nh, 2*nh, 3*nh]
        for side in ('ih', 'hh'):
            w[name+'.weight_'+side+suffix][rows, :] = 0.0
            w[name+'.bias_'+side+suffix][rows] = 0.0
        w[name+'.weight_ih'+suffix][2*nh, col] = 1.0
        w[name+'.bias_ih'+suffix][nh] = forget
    w['decoder.gate_layer.linear_layer.weight'].mul_(0.01)
    w['decoder.gate_layer.linear_layer.weight'][0, 0] = 6.0
    w['decoder.gate_layer.linear_layer.bias'][0] = -0.816
    return p, ids, lengths, w


def _pack(mel, post, gate, align, lengths, p, batch, width):
    steps = mel.shape[-1]
    if gate.ndim == 3 and gate.shape[-1] == 1:
        gate = gate.squeeze(-1)
    assert 0 < steps <= p.max_decoder_steps
    assert mel.shape == post.shape == (batch, p.n_mel_channels, steps)
    assert gate.shape == (batch, steps)
    assert align.shape == (batch, steps, width)
    assert lengths.shape == (batch,)
    assert lengths.dtype in (torch.int32, torch.int64)
    assert all(x.dtype == D for x in (mel, post, gate, align))
    assert all(x.device == mel.device for x in (post, gate, align, lengths))
    assert bool(((lengths > 0) & (lengths <= steps)).all())
    assert int(lengths.max().item()) == steps
    return torch.cat([x.reshape(-1) for x in (mel, post, gate, align, lengths.to(D))])


@torch.no_grad()
def reference(seed):
    p, ids, lengths, w = _fixture(seed)

    def z(*shape):
        return torch.zeros(*shape, dtype=D, device='cpu')

    def linear(x, name):
        k = name+'.linear_layer.'
        y = x @ w[k+'weight'].T
        if k+'bias' in w:
            y = y + w[k+'bias']
        return y

    def conv(x, name):
        k = name+'.conv.'
        weight = w[k+'weight']
        width = weight.shape[2]
        pad = width//2
        windows = F.pad(x, (0, 0, pad, pad)).unfold(0, width, 1)
        y = windows.reshape(x.shape[0], -1) @ weight.flatten(1).T
        if k+'bias' in w:
            y = y + w[k+'bias']
        return y

    def bank(x, name):
        y = conv(x, name+'.0')
        k = name+'.1.'
        y = (y-w[k+'running_mean']) * torch.rsqrt(w[k+'running_var']+1e-5)
        return y*w[k+'weight']+w[k+'bias']

    def cell(x, state, name, suffix=''):
        h, c = state
        a = x @ w[name+'.weight_ih'+suffix].T + w[name+'.bias_ih'+suffix]
        a = a + h @ w[name+'.weight_hh'+suffix].T + w[name+'.bias_hh'+suffix]
        i, f, u, o = a.chunk(4, dim=-1)
        c = f.sigmoid()*c + i.sigmoid()*u.tanh()
        return o.sigmoid()*c.tanh(), c

    def encode(tokens):
        x = w['embedding.weight'][tokens]
        for j in range(p.encoder_n_convolutions):
            x = bank(x, 'encoder.convolutions.'+str(j)).relu()
        directions = []
        for reverse in (False, True):
            suffix = '_l0_reverse' if reverse else '_l0'
            state = (z(8), z(8))
            seq = []
            for row in (x.flip(0) if reverse else x):
                state = cell(row, state, ENC, suffix)
                seq.append(state[0])
            directions.append(torch.stack(seq[::-1] if reverse else seq))
        return torch.cat(directions, dim=1)

    def decode_one(tokens):
        memory = encode(tokens)
        keys = linear(memory, AL+'memory_layer')
        att = (z(20), z(20))
        dec = (z(24), z(24))
        context = z(16)
        previous = z(len(tokens))
        cumulative = z(len(tokens))
        frame = z(80)
        frames, gates, alignments = [], [], []
        for _ in range(p.max_decoder_steps):
            x = frame
            for j in range(2):
                x = linear(x, 'decoder.prenet.layers.'+str(j)).relu()
            att = cell(torch.cat((x, context)), att, ATT)
            loc = conv(torch.stack((previous, cumulative), dim=1), LOC+'location_conv')
            loc = linear(loc, LOC+'location_dense')
            q = linear(att[0], AL+'query_layer')
            scores = linear((q+loc+keys).tanh(), AL+'v').squeeze(-1)
            prob = (scores-scores.max()).exp()
            previous = prob/prob.sum()
            cumulative = cumulative+previous
            context = (previous[:, None]*memory).sum(dim=0)
            dec = cell(torch.cat((att[0], context)), dec, DEC)
            features = torch.cat((dec[0], context))
            frame = linear(features, 'decoder.linear_projection')
            gate = linear(features, 'decoder.gate_layer').squeeze(-1)
            frames.append(frame)
            gates.append(gate)
            alignments.append(previous)
            if gate.sigmoid().item() > p.gate_threshold:
                break
        raw = torch.stack(frames)
        residual = raw
        for j in range(p.postnet_n_convolutions):
            residual = bank(residual, 'postnet.convolutions.'+str(j))
            if j+1 < p.postnet_n_convolutions:
                residual = residual.tanh()
        return raw.T, (raw+residual).T, torch.stack(gates), torch.stack(alignments)

    rows = [decode_one(ids[b, :n]) for b, n in enumerate(lengths.tolist())]
    sizes = [r[2].numel() for r in rows]
    if len(set(sizes)) != 3 or max(sizes) != p.max_decoder_steps:
        raise RuntimeError('测试数据未覆盖异步停止和解码上限')
    if not any(r[2][-1].item() <= 0 for r in rows):
        raise RuntimeError('缺少达到解码上限的样本')
    batch, width = ids.shape
    steps = max(sizes)
    mel = z(batch, 80, steps)
    post = z(batch, 80, steps)
    gate = z(batch, steps)
    align = z(batch, steps, width)
    for b, (m, y, v, a) in enumerate(rows):
        n = sizes[b]
        mel[b, :, :n] = m
        post[b, :, :n] = y
        gate[b, :n] = v
        align[b, :n, :a.shape[1]] = a
    out_lengths = torch.tensor(sizes, dtype=torch.long, device='cpu')
    return _pack(mel, post, gate, align, out_lengths, p, batch, width)


@torch.no_grad()
def candidate(seed):
    from model import Tacotron2
    p, ids, lengths, weights = _fixture(seed)
    net = Tacotron2(p).double().eval()
    net.load_state_dict(weights, strict=True)
    device = torch.device('cuda', torch.cuda.current_device())
    net = net.to(device)
    ids = ids.to(device)
    lengths = lengths.to(device)
    # Exercise the original entry point unchanged when it lacks length support.
    # The extended interface must return the actual per-sample stopping lengths.
    params = inspect.signature(net.inference).parameters
    if 'input_lengths' in params:
        outputs = net.inference(ids, input_lengths=lengths)
    else:
        outputs = net.inference(ids)
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 5:
        raise RuntimeError('批量推理未返回 Mel、Postnet Mel、门控、对齐及逐样本有效长度')
    mel, post, gate, align, out_lengths = outputs
    if not all(isinstance(x, torch.Tensor) and x.device == device for x in outputs):
        raise RuntimeError('推理结果必须全部位于当前 GPU')
    return _pack(mel, post, gate, align, out_lengths, p, ids.shape[0], ids.shape[1])
