#if TRAINER_MLX
import Foundation
import MLX
import MLXNN

// Build 9 — SD1.5 modules in MLX, LDM semantics, NHWC throughout.
// The module tree mirrors the trainer-side weight names produced by
// SDWeightMap (which enforces the load contract against the
// checkpoint). Structure choices deliberately avoid exotic
// reflection: homogeneous arrays of final classes, no optionals —
// skip connections live in parallel arrays at UNet level, indexed
// by the same block schedules the weight map uses.

// MARK: - norm helpers (fp32 compute, like the reference)

func groupNorm32(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray, groups: Int = 32) -> MLXArray {
    let (B, H, W, C) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    var x32 = x.asType(.float32).reshaped(B, H, W, groups, C / groups)
    let mean = x32.mean(axes: [1, 2, 4], keepDims: true)
    let variance = x32.variance(axes: [1, 2, 4], keepDims: true)
    x32 = (x32 - mean) / sqrt(variance + 1e-5)
    let y = x32.reshaped(B, H, W, C) * w.asType(.float32) + b.asType(.float32)
    return y.asType(x.dtype)
}

func layerNorm32(_ x: MLXArray, _ w: MLXArray?, _ b: MLXArray?) -> MLXArray {
    var x32 = x.asType(.float32)
    let mean = x32.mean(axes: [-1], keepDims: true)
    let variance = x32.variance(axes: [-1], keepDims: true)
    x32 = (x32 - mean) / sqrt(variance + 1e-5)
    if let w, let b {
        x32 = x32 * w.asType(.float32) + b.asType(.float32)
    }
    return x32.asType(x.dtype)
}

func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }

/// Guided-diffusion timestep embedding, exactly as the vendored
/// ggml op computes it: freq_j = exp(-ln(10000) * j / half),
/// layout [cos(t*freq) ‖ sin(t*freq)].
func timestepEmbedding(_ t: MLXArray, dim: Int = 320) -> MLXArray {
    let half = dim / 2
    let steps = MLXArray((0 ..< half).map { Float($0) })
    let freqs = exp(-log(MLXArray(10000.0)) * steps / Float(half))
    let args = t.asType(.float32).expandedDimensions(axis: 1) * freqs.expandedDimensions(axis: 0)
    return concatenated([cos(args), sin(args)], axis: -1)
}

// MARK: - parameter holders

/// GroupNorm/LayerNorm affine pair (raw arrays — no MLXNN norm
/// module, so the semantics above are the only ones in play).
final class NormP: Module {
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var bias: MLXArray
    init(channels: Int) {
        _weight.wrappedValue = MLXArray.ones([channels])
        _bias.wrappedValue = MLXArray.zeros([channels])
    }
}

/// Linear + LoRA delta: y = base(x) + (x @ A) @ B, A/B fp32,
/// B zero-initialised so a fresh adapter is exactly the base model.
/// Only A/B are ever unfrozen.
final class LoRALinear: Module {
    @ModuleInfo var base: Linear
    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray
    let rank: Int
    init(input: Int, output: Int, bias: Bool, rank: Int) {
        self.rank = rank
        _base.wrappedValue = Linear(input, output, bias: bias)
        _loraA.wrappedValue = MLXArray.zeros([input, rank], dtype: .float32)
        _loraB.wrappedValue = MLXArray.zeros([rank, output], dtype: .float32)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = base(x)
        let a = loraA.asType(x.dtype)
        let b = loraB.asType(x.dtype)
        y = y + matmul(matmul(x, a), b)
        return y
    }
}

/// Conv2d + LoRA delta: delta = conv1x1_B(conv_kxk_A(x)) with the
/// base conv's stride/padding, A/B fp32, B zero-initialised.
final class LoRAConv2d: Module {
    @ModuleInfo var base: Conv2d
    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray
    let rank: Int
    let stride: Int
    let padding: Int
    init(input: Int, output: Int, kernel: Int, stride: Int = 1, padding: Int = 0, rank: Int) {
        self.rank = rank
        self.stride = stride
        self.padding = padding
        _base.wrappedValue = Conv2d(inputChannels: input, outputChannels: output, kernelSize: .init(kernel), stride: .init(stride), padding: .init(padding), bias: true)
        _loraA.wrappedValue = MLXArray.zeros([rank, kernel, kernel, input], dtype: .float32)
        _loraB.wrappedValue = MLXArray.zeros([output, 1, 1, rank], dtype: .float32)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = base(x)
        let a = loraA.asType(x.dtype)
        let b = loraB.asType(x.dtype)
        let d = MLX.conv2d(x, a, stride: .init(stride), padding: .init(padding))
        y = y + MLX.conv2d(d, b)
        return y
    }
}

// MARK: - UNet blocks

final class ResBlock: Module {
    @ModuleInfo(key: "gn1") var gn1: NormP
    @ModuleInfo(key: "conv1") var conv1: LoRAConv2d
    @ModuleInfo(key: "emb") var emb: Linear
    @ModuleInfo(key: "gn2") var gn2: NormP
    @ModuleInfo(key: "conv2") var conv2: LoRAConv2d
    init(input: Int, output: Int, rank: Int) {
        _gn1.wrappedValue = NormP(channels: input)
        _conv1.wrappedValue = LoRAConv2d(input: input, output: output, kernel: 3, padding: 1, rank: rank)
        _emb.wrappedValue = Linear(1280, output, bias: true)
        _gn2.wrappedValue = NormP(channels: output)
        _conv2.wrappedValue = LoRAConv2d(input: output, output: output, kernel: 3, padding: 1, rank: rank)
    }
    /// skip is supplied by the UNet (parallel array) — nil = identity.
    func callAsFunction(_ x: MLXArray, temb: MLXArray, skip: LoRAConv2d?) -> MLXArray {
        var h = groupNorm32(x, gn1.weight, gn1.bias)
        h = conv1(silu(h))
        let e = self.emb(silu(temb))  // [B, out]
        h = h + e.reshaped(e.dim(0), 1, 1, e.dim(1))
        h = groupNorm32(h, gn2.weight, gn2.bias)
        h = conv2(silu(h))
        let s = skip?(x) ?? x
        return s + h
    }
}

final class SpatialTransformer: Module {
    @ModuleInfo(key: "norm") var norm: NormP
    @ModuleInfo(key: "proj_in") var projIn: LoRAConv2d
    @ModuleInfo(key: "ln1") var ln1: NormP
    @ModuleInfo(key: "attn1_q") var attn1Q: LoRALinear
    @ModuleInfo(key: "attn1_k") var attn1K: LoRALinear
    @ModuleInfo(key: "attn1_v") var attn1V: LoRALinear
    @ModuleInfo(key: "attn1_out") var attn1Out: LoRALinear
    @ModuleInfo(key: "ln2") var ln2: NormP
    @ModuleInfo(key: "attn2_q") var attn2Q: LoRALinear
    @ModuleInfo(key: "attn2_k") var attn2K: LoRALinear
    @ModuleInfo(key: "attn2_v") var attn2V: LoRALinear
    @ModuleInfo(key: "attn2_out") var attn2Out: LoRALinear
    @ModuleInfo(key: "ln3") var ln3: NormP
    @ModuleInfo(key: "ff_in") var ffIn: LoRALinear
    @ModuleInfo(key: "ff_out") var ffOut: LoRALinear
    @ModuleInfo(key: "proj_out") var projOut: LoRAConv2d
    let channels: Int
    init(channels: Int, rank: Int) {
        self.channels = channels
        _norm.wrappedValue = NormP(channels: channels)
        _projIn.wrappedValue = LoRAConv2d(input: channels, output: channels, kernel: 1, rank: rank)
        _ln1.wrappedValue = NormP(channels: channels)
        _attn1Q.wrappedValue = LoRALinear(input: channels, output: channels, bias: false, rank: rank)
        _attn1K.wrappedValue = LoRALinear(input: channels, output: channels, bias: false, rank: rank)
        _attn1V.wrappedValue = LoRALinear(input: channels, output: channels, bias: false, rank: rank)
        _attn1Out.wrappedValue = LoRALinear(input: channels, output: channels, bias: true, rank: rank)
        _ln2.wrappedValue = NormP(channels: channels)
        _attn2Q.wrappedValue = LoRALinear(input: channels, output: channels, bias: false, rank: rank)
        _attn2K.wrappedValue = LoRALinear(input: 768, output: channels, bias: false, rank: rank)
        _attn2V.wrappedValue = LoRALinear(input: 768, output: channels, bias: false, rank: rank)
        _attn2Out.wrappedValue = LoRALinear(input: channels, output: channels, bias: true, rank: rank)
        _ln3.wrappedValue = NormP(channels: channels)
        _ffIn.wrappedValue = LoRALinear(input: channels, output: channels * 8, bias: true, rank: rank)
        _ffOut.wrappedValue = LoRALinear(input: channels * 4, output: channels, bias: true, rank: rank)
        _projOut.wrappedValue = LoRAConv2d(input: channels, output: channels, kernel: 1, rank: rank)
    }

    private func attention(_ x: MLXArray, context: MLXArray,
                           q: LoRALinear, k: LoRALinear, v: LoRALinear,
                           out: LoRALinear) -> MLXArray {
        let heads = 8
        let d = channels / heads
        let B = x.dim(0)
        var qA = q(x)
        var kA = k(context)
        var vA = v(context)
        let S = qA.dim(1), Sk = kA.dim(1)
        qA = qA.reshaped(B, S, heads, d).transposed(0, 2, 1, 3)
        kA = kA.reshaped(B, Sk, heads, d).transposed(0, 2, 1, 3)
        vA = vA.reshaped(B, Sk, heads, d).transposed(0, 2, 1, 3)
        let scores = matmul(qA, kA.transposed(0, 1, 3, 2)) * Float(pow(Double(d), -0.5))
        let probs = softmax(scores.asType(.float32), axis: -1).asType(x.dtype)
        let attended = matmul(probs, vA).transposed(0, 2, 1, 3).reshaped(B, S, channels)
        return out(attended)
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
        let residual = x
        var h = groupNorm32(x, norm.weight, norm.bias)
        h = projIn(h)
        let (B, H, W) = (h.dim(0), h.dim(1), h.dim(2))
        h = h.reshaped(B, H * W, channels)
        var hh = layerNorm32(h, ln1.weight, ln1.bias)
        h = h + attention(hh, context: hh, q: attn1Q, k: attn1K, v: attn1V, out: attn1Out)
        hh = layerNorm32(h, ln2.weight, ln2.bias)
        h = h + attention(hh, context: context, q: attn2Q, k: attn2K, v: attn2V, out: attn2Out)
        hh = layerNorm32(h, ln3.weight, ln3.bias)
        let ff = ffIn(hh)
        let inner = ff.dim(2) / 2
        let a = ff[0..., 0..., ..<inner]
        let g = ff[0..., 0..., inner...]
        h = h + ffOut(a * gelu(g))
        h = h.reshaped(B, H, W, channels)
        h = projOut(h)
        return h + residual
    }
}

final class TimeEmbed: Module {
    @ModuleInfo(key: "0") var l0: Linear
    @ModuleInfo(key: "2") var l2: Linear
    override init() {
        _l0.wrappedValue = Linear(320, 1280, bias: true)
        _l2.wrappedValue = Linear(1280, 1280, bias: true)
    }
    func callAsFunction(_ t: MLXArray) -> MLXArray {
        // timestepEmbedding is computed fp32; the linears hold the
        // checkpoint's dtype (fp16) — cast at the boundary.
        l2(silu(l0(timestepEmbedding(t).asType(l0.weight.dtype))))
    }
}

/// The SD1.5 UNet. Arrays follow SDWeightMap's schedules:
/// in_res 8 (input blocks 1,2,4,5,7,8,10,11), in_attn 6 (1,2,4,5,7,8),
/// in_down 3 (3,6,9), in_skip 2 (blocks 4,7), out_res 12,
/// out_attn 9 (output blocks 3..11), out_up 3 (2,5,8), out_skip 12.
final class SDUNet: Module {
    @ModuleInfo(key: "time_embed") var timeEmbed: TimeEmbed
    @ModuleInfo(key: "in_conv") var inConv: Conv2d
    @ModuleInfo(key: "in_res") var inRes: [ResBlock]
    @ModuleInfo(key: "in_attn") var inAttn: [SpatialTransformer]
    @ModuleInfo(key: "in_down") var inDown: [Conv2d]
    @ModuleInfo(key: "in_skip") var inSkip: [LoRAConv2d]
    @ModuleInfo(key: "mid_res_0") var midRes0: ResBlock
    @ModuleInfo(key: "mid_attn") var midAttn: SpatialTransformer
    @ModuleInfo(key: "mid_res_1") var midRes1: ResBlock
    @ModuleInfo(key: "out_res") var outRes: [ResBlock]
    @ModuleInfo(key: "out_attn") var outAttn: [SpatialTransformer]
    @ModuleInfo(key: "out_up") var outUp: [Conv2d]
    @ModuleInfo(key: "out_skip") var outSkip: [LoRAConv2d]
    @ModuleInfo(key: "out_norm") var outNorm: NormP
    @ModuleInfo(key: "out_conv") var outConv: Conv2d

    init(rank: Int) {
        _timeEmbed.wrappedValue = TimeEmbed()
        _inConv.wrappedValue = Conv2d(inputChannels: 4, outputChannels: 320, kernelSize: 3, padding: 1, bias: true)
        let inResDims = [(320, 320), (320, 320), (320, 640), (640, 640),
                         (640, 1280), (1280, 1280), (1280, 1280), (1280, 1280)]
        _inRes.wrappedValue = inResDims.map { ResBlock(input: $0.0, output: $0.1, rank: rank) }
        let inAttnCh = [320, 320, 640, 640, 1280, 1280]
        _inAttn.wrappedValue = inAttnCh.map { SpatialTransformer(channels: $0, rank: rank) }
        _inDown.wrappedValue = [320, 640, 1280].map {
            Conv2d(inputChannels: $0, outputChannels: $0, kernelSize: 3, stride: 2, padding: 1, bias: true)
        }
        _inSkip.wrappedValue = [
            LoRAConv2d(input: 320, output: 640, kernel: 1, rank: rank),
            LoRAConv2d(input: 640, output: 1280, kernel: 1, rank: rank),
        ]
        _midRes0.wrappedValue = ResBlock(input: 1280, output: 1280, rank: rank)
        _midAttn.wrappedValue = SpatialTransformer(channels: 1280, rank: rank)
        _midRes1.wrappedValue = ResBlock(input: 1280, output: 1280, rank: rank)
        let outResDims = [(2560, 1280), (2560, 1280), (2560, 1280), (2560, 1280),
                          (2560, 1280), (1920, 1280), (1920, 640), (1280, 640),
                          (960, 640), (960, 320), (640, 320), (640, 320)]
        _outRes.wrappedValue = outResDims.map { ResBlock(input: $0.0, output: $0.1, rank: rank) }
        let outAttnCh = [1280, 1280, 1280, 640, 640, 640, 320, 320, 320]
        _outAttn.wrappedValue = outAttnCh.map { SpatialTransformer(channels: $0, rank: rank) }
        _outUp.wrappedValue = [1280, 1280, 640].map {
            Conv2d(inputChannels: $0, outputChannels: $0, kernelSize: 3, padding: 1, bias: true)
        }
        _outSkip.wrappedValue = outResDims.map {
            LoRAConv2d(input: $0.0, output: $0.1, kernel: 1, rank: rank)
        }
        _outNorm.wrappedValue = NormP(channels: 320)
        _outConv.wrappedValue = Conv2d(inputChannels: 320, outputChannels: 4, kernelSize: 3, padding: 1, bias: true)
    }

    /// skip index for in_res idx (blocks 4 and 7 = in_res 2 and 4)
    private func inSkipFor(_ resIdx: Int) -> LoRAConv2d? {
        switch resIdx {
        case 2: return inSkip[0]
        case 4: return inSkip[1]
        default: return nil
        }
    }

    func callAsFunction(_ x: MLXArray, t: MLXArray, context: MLXArray) -> MLXArray {
        let emb = timeEmbed(t)
        var hs: [MLXArray] = []
        var h = inConv(x)
        hs.append(h)
        // input schedule mirrors SDWeightMap.IN_SCHEDULE
        let inKinds = ["ra", "ra", "d", "ra", "ra", "d", "ra", "ra", "d", "r", "r"]
        var ri = 0, ai = 0, di = 0
        for kind in inKinds {
            switch kind {
            case "ra":
                h = inRes[ri](h, temb: emb, skip: inSkipFor(ri))
                ri += 1
                h = inAttn[ai](h, context: context)
                ai += 1
            case "r":
                h = inRes[ri](h, temb: emb, skip: inSkipFor(ri))
                ri += 1
            default:
                h = inDown[di](h)
                di += 1
            }
            hs.append(h)
        }
        h = midRes0(h, temb: emb, skip: nil)
        h = midAttn(h, context: context)
        h = midRes1(h, temb: emb, skip: nil)
        var oi = 0, oai = 0, oui = 0
        for block in 0 ..< 12 {
            h = concatenated([h, hs.removeLast()], axis: -1)
            h = outRes[oi](h, temb: emb, skip: outSkip[oi])
            oi += 1
            if block >= 3 {
                h = outAttn[oai](h, context: context)
                oai += 1
            }
            if block == 2 || block == 5 || block == 8 {
                h = repeated(h, count: 2, axis: 1)
                h = repeated(h, count: 2, axis: 2)
                h = outUp[oui](h)
                oui += 1
            }
        }
        h = groupNorm32(h, outNorm.weight, outNorm.bias)
        return outConv(silu(h))
    }
}

// MARK: - VAE encoder (frozen; latents for training)

final class VAEResBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: NormP
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "norm2") var norm2: NormP
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    init(input: Int, output: Int) {
        _norm1.wrappedValue = NormP(channels: input)
        _conv1.wrappedValue = Conv2d(inputChannels: input, outputChannels: output, kernelSize: 3, padding: 1, bias: true)
        _norm2.wrappedValue = NormP(channels: output)
        _conv2.wrappedValue = Conv2d(inputChannels: output, outputChannels: output, kernelSize: 3, padding: 1, bias: true)
    }
    func callAsFunction(_ x: MLXArray, shortcut: Conv2d?) -> MLXArray {
        var h = groupNorm32(x, norm1.weight, norm1.bias)
        h = conv1(silu(h))
        h = groupNorm32(h, norm2.weight, norm2.bias)
        h = conv2(silu(h))
        let s = shortcut?(x) ?? x
        return s + h
    }
}

/// Encoder half of the SD1.5 KL VAE + quant_conv. Downsample uses
/// LDM's asymmetric (right/bottom) zero pad before the stride-2 conv.
final class VAEEncoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "res") var res: [VAEResBlock]       // down.0.0, down.0.1, down.1.0, ... down.3.1
    @ModuleInfo(key: "down") var down: [Conv2d]          // stages 0,1,2
    @ModuleInfo(key: "shortcut") var shortcut: [Conv2d]  // down.1.block.0, down.2.block.0
    @ModuleInfo(key: "mid_res_1") var midRes1: VAEResBlock
    @ModuleInfo(key: "mid_norm") var midNorm: NormP
    @ModuleInfo(key: "mid_q") var midQ: Conv2d
    @ModuleInfo(key: "mid_k") var midK: Conv2d
    @ModuleInfo(key: "mid_v") var midV: Conv2d
    @ModuleInfo(key: "mid_proj") var midProj: Conv2d
    @ModuleInfo(key: "mid_res_2") var midRes2: VAEResBlock
    @ModuleInfo(key: "norm_out") var normOut: NormP
    @ModuleInfo(key: "conv_out") var convOut: Conv2d
    @ModuleInfo(key: "quant_conv") var quantConv: Conv2d

    override init() {
        _convIn.wrappedValue = Conv2d(inputChannels: 3, outputChannels: 128, kernelSize: 3, padding: 1, bias: true)
        let dims = [(128, 128), (128, 128), (128, 256), (256, 256),
                    (256, 512), (512, 512), (512, 512), (512, 512)]
        _res.wrappedValue = dims.map { VAEResBlock(input: $0.0, output: $0.1) }
        _down.wrappedValue = [128, 256, 512].map {
            Conv2d(inputChannels: $0, outputChannels: $0, kernelSize: 3, stride: 2, padding: 0, bias: true)
        }
        _shortcut.wrappedValue = [
            Conv2d(inputChannels: 128, outputChannels: 256, kernelSize: 1, bias: true),
            Conv2d(inputChannels: 256, outputChannels: 512, kernelSize: 1, bias: true),
        ]
        _midRes1.wrappedValue = VAEResBlock(input: 512, output: 512)
        _midNorm.wrappedValue = NormP(channels: 512)
        _midQ.wrappedValue = Conv2d(inputChannels: 512, outputChannels: 512, kernelSize: 1, bias: true)
        _midK.wrappedValue = Conv2d(inputChannels: 512, outputChannels: 512, kernelSize: 1, bias: true)
        _midV.wrappedValue = Conv2d(inputChannels: 512, outputChannels: 512, kernelSize: 1, bias: true)
        _midProj.wrappedValue = Conv2d(inputChannels: 512, outputChannels: 512, kernelSize: 1, bias: true)
        _midRes2.wrappedValue = VAEResBlock(input: 512, output: 512)
        _normOut.wrappedValue = NormP(channels: 512)
        _convOut.wrappedValue = Conv2d(inputChannels: 512, outputChannels: 8, kernelSize: 3, padding: 1, bias: true)
        _quantConv.wrappedValue = Conv2d(inputChannels: 8, outputChannels: 8, kernelSize: 1, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = convIn(x)
        var ri = 0
        for stage in 0 ..< 4 {
            for b in 0 ..< 2 {
                // nin_shortcut exists on down.1.block.0 (res idx 2)
                // and down.2.block.0 (res idx 4)
                let sc: Conv2d? = ri == 2 ? shortcut[0] : (ri == 4 ? shortcut[1] : nil)
                h = res[ri](h, shortcut: sc)
                ri += 1
            }
            if stage < 3 {
                // LDM VAE Downsample pads (0,1) on H and W (bottom/right)
                let zb = MLXArray.zeros([h.dim(0), 1, h.dim(2), h.dim(3)], dtype: h.dtype)
                h = concatenated([h, zb], axis: 1)
                let zr = MLXArray.zeros([h.dim(0), h.dim(1), 1, h.dim(3)], dtype: h.dtype)
                h = concatenated([h, zr], axis: 2)
                h = down[stage](h)
            }
        }
        h = midRes1(h, shortcut: nil)
        // AttnBlock (single head over HW, scale C^-0.5)
        let residual = h
        let hh = groupNorm32(h, midNorm.weight, midNorm.bias)
        let q = midQ(hh), k = midK(hh), v = midV(hh)
        let (B, H, W, C) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let qF = q.reshaped(B, H * W, C)
        let kF = k.transposed(0, 3, 1, 2).reshaped(B, C, H * W)
        let probs = softmax((matmul(qF, kF) * Float(pow(Double(C), -0.5))).asType(.float32), axis: -1)
        let vF = v.transposed(0, 3, 1, 2).reshaped(B, C, H * W)
        var att = matmul(vF, probs.asType(v.dtype).transposed(0, 2, 1))
        att = att.reshaped(B, C, H, W).transposed(0, 2, 3, 1)
        h = residual + midProj(att)
        h = midRes2(h, shortcut: nil)
        h = silu(groupNorm32(h, normOut.weight, normOut.bias))
        h = convOut(h)
        h = quantConv(h)
        return h[0..., 0..., 0..., ..<4] * 0.18215
    }
}

// MARK: - CLIP text encoder (frozen; caption embedding, computed once)

final class CLIPLayer: Module {
    @ModuleInfo(key: "ln1") var ln1: NormP
    @ModuleInfo(key: "q") var q: Linear
    @ModuleInfo(key: "k") var k: Linear
    @ModuleInfo(key: "v") var v: Linear
    @ModuleInfo(key: "out") var out: Linear
    @ModuleInfo(key: "ln2") var ln2: NormP
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    override init() {
        _ln1.wrappedValue = NormP(channels: 768)
        _q.wrappedValue = Linear(768, 768, bias: true)
        _k.wrappedValue = Linear(768, 768, bias: true)
        _v.wrappedValue = Linear(768, 768, bias: true)
        _out.wrappedValue = Linear(768, 768, bias: true)
        _ln2.wrappedValue = NormP(channels: 768)
        _fc1.wrappedValue = Linear(768, 3072, bias: true)
        _fc2.wrappedValue = Linear(3072, 768, bias: true)
    }
    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        var h = layerNorm32(x, ln1.weight, ln1.bias)
        let B = x.dim(0), S = x.dim(1)
        let qA = q(h).reshaped(B, S, 12, 64).transposed(0, 2, 1, 3)
        let kA = k(h).reshaped(B, S, 12, 64).transposed(0, 2, 1, 3)
        let vA = v(h).reshaped(B, S, 12, 64).transposed(0, 2, 1, 3)
        let probs = softmax((matmul(qA, kA.transposed(0, 1, 3, 2)) * 0.125 + mask).asType(.float32), axis: -1)
        let att = matmul(probs.asType(x.dtype), vA).transposed(0, 2, 1, 3).reshaped(B, S, 768)
        var y = x + out(att)
        h = layerNorm32(y, ln2.weight, ln2.bias)
        h = fc1(h)
        h = h * sigmoid(MLXArray(1.702) * h) // quick_gelu
        y = y + fc2(h)
        return y
    }
}

final class CLIPTextEncoder: Module {
    @ParameterInfo(key: "token_embedding.weight") var tokenEmbedding: MLXArray
    @ParameterInfo(key: "position_embedding.weight") var positionEmbedding: MLXArray
    @ModuleInfo(key: "layers") var layers: [CLIPLayer]
    @ModuleInfo(key: "final_ln") var finalLn: NormP
    override init() {
        _tokenEmbedding.wrappedValue = MLXArray.zeros([49408, 768])
        _positionEmbedding.wrappedValue = MLXArray.zeros([77, 768])
        _layers.wrappedValue = (0 ..< 12).map { _ in CLIPLayer() }
        _finalLn.wrappedValue = NormP(channels: 768)
    }
    func callAsFunction(_ ids: [Int32]) -> MLXArray {
        var x = tokenEmbedding[MLXArray(ids)] + positionEmbedding
        x = x.expandedDimensions(axis: 0)
        let S = ids.count
        // causal mask: -1e4 above the diagonal (fp16-safe magnitude)
        var maskVals = [Float](repeating: 0, count: S * S)
        for i in 0 ..< S {
            for j in (i + 1) ..< S { maskVals[i * S + j] = -1e4 }
        }
        let mask = MLXArray(maskVals, [S, S]).asType(x.dtype)
        for layer in layers {
            x = layer(x, mask: mask)
        }
        return layerNorm32(x, finalLn.weight, finalLn.bias)
    }
}
#endif
