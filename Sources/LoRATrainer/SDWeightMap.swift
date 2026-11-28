#if TRAINER_MLX
import Foundation
import MLX
import MLXNN

// Build 9 — checkpoint → module-tree weight mapping for the SD1.5
// Realistic Vision file, with the WeightIO-style contract: after
// mapping, the produced key set must equal the module's parameter
// key set minus its LoRA A/B arrays — 0 missing, 0 unused, shapes
// verified by update(parameters:verify:). Any drift throws, loudly,
// instead of silently training a scrambled model.
//
// Layout transforms (checkpoint → MLX):
//   Linear weights: none — checkpoint [O, I] IS the MLX layout.
//   Conv weights:   [O, I, kH, kW] → [O, kH, kW, I].
//   Norms/embeddings: as-is.

public enum SDMapError: Error, CustomStringConvertible {
    case missing(String)
    case contractMismatch(missing: [String], unused: [String])
    public var description: String {
        switch self {
        case .missing(let k): return "checkpoint tensor missing: \(k)"
        case .contractMismatch(let m, let u):
            return "weight contract mismatch — module params not in file: \(m.prefix(6)); file tensors unused: \(u.prefix(6))"
        }
    }
}

struct LoRASite {
    var path: String      // module path of the adapter, e.g. "in_attn.0.attn1_q"
    var ldmPath: String   // LDM module path for kohya export, e.g. "input_blocks.1.1.transformer_blocks.0.attn1.to_q"
    var isConv: Bool
    var fanIn: Int
}

final class MapBuilder {
    let raw: [String: MLXArray]
    var used: Set<String> = []
    var out: [String: MLXArray] = [:]
    var sites: [LoRASite] = []

    init(_ raw: [String: MLXArray]) { self.raw = raw }

    func take(_ key: String) throws -> MLXArray {
        guard let a = raw[key] else { throw SDMapError.missing(key) }
        used.insert(key)
        return a
    }
    func has(_ key: String) -> Bool { raw[key] != nil }

    func linear(_ name: String, _ ldm: String) throws {
        out[name + ".weight"] = try take(ldm + ".weight")
        if has(ldm + ".bias") { out[name + ".bias"] = try take(ldm + ".bias") }
    }
    func conv(_ name: String, _ ldm: String) throws {
        out[name + ".weight"] = try take(ldm + ".weight").transposed(0, 2, 3, 1)
        out[name + ".bias"] = try take(ldm + ".bias")
    }
    func norm(_ name: String, _ ldm: String) throws {
        out[name + ".weight"] = try take(ldm + ".weight")
        out[name + ".bias"] = try take(ldm + ".bias")
    }
    /// LoRA-adapted linear: base weight lands at "<name>.base.*".
    func loraLinear(_ name: String, _ ldm: String, ldmPath: String) throws {
        try linear(name + ".base", ldm)
        let w = out[name + ".base.weight"]!
        sites.append(LoRASite(path: name, ldmPath: ldmPath, isConv: false, fanIn: w.dim(1)))
    }
    func loraConv(_ name: String, _ ldm: String, ldmPath: String, kernel: Int) throws {
        try conv(name + ".base", ldm)
        let w = out[name + ".base.weight"]!  // [O, kH, kW, I]
        sites.append(LoRASite(path: name, ldmPath: ldmPath, isConv: true,
                              fanIn: w.dim(3) * kernel * kernel))
    }

    func resBlock(_ name: String, _ ldm: String, ldmPath: String, hasSkip: Bool) throws {
        try norm(name + ".gn1", ldm + ".in_layers.0")
        try loraConv(name + ".conv1", ldm + ".in_layers.2", ldmPath: ldmPath + ".in_layers.2", kernel: 3)
        try linear(name + ".emb", ldm + ".emb_layers.1")
        try norm(name + ".gn2", ldm + ".out_layers.0")
        try loraConv(name + ".conv2", ldm + ".out_layers.3", ldmPath: ldmPath + ".out_layers.3", kernel: 3)
        _ = hasSkip  // skip convs are mapped from the UNet-level parallel arrays
    }

    func transformer(_ name: String, _ ldm: String, ldmPath: String) throws {
        try norm(name + ".norm", ldm + ".norm")
        try loraConv(name + ".proj_in", ldm + ".proj_in", ldmPath: ldmPath + ".proj_in", kernel: 1)
        let tb = ldm + ".transformer_blocks.0"
        let tbPath = ldmPath + ".transformer_blocks.0"
        try norm(name + ".ln1", tb + ".norm1")
        for an in ["attn1", "attn2"] {
            try loraLinear(name + ".\(an)_q", tb + ".\(an).to_q", ldmPath: tbPath + ".\(an).to_q")
            try loraLinear(name + ".\(an)_k", tb + ".\(an).to_k", ldmPath: tbPath + ".\(an).to_k")
            try loraLinear(name + ".\(an)_v", tb + ".\(an).to_v", ldmPath: tbPath + ".\(an).to_v")
            try loraLinear(name + ".\(an)_out", tb + ".\(an).to_out.0", ldmPath: tbPath + ".\(an).to_out.0")
        }
        try norm(name + ".ln2", tb + ".norm2")
        try norm(name + ".ln3", tb + ".norm3")
        try loraLinear(name + ".ff_in", tb + ".ff.net.0.proj", ldmPath: tbPath + ".ff.net.0.proj")
        try loraLinear(name + ".ff_out", tb + ".ff.net.2", ldmPath: tbPath + ".ff.net.2")
        try loraConv(name + ".proj_out", ldm + ".proj_out", ldmPath: ldmPath + ".proj_out", kernel: 1)
    }
}

enum SDWeightMap {
    static let DM = "model.diffusion_model"
    static let ENC = "first_stage_model.encoder"
    static let TE = "cond_stage_model.transformer.text_model"
    static let inResLDM = [1, 2, 4, 5, 7, 8, 10, 11]
    static let inAttnLDM = [1, 2, 4, 5, 7, 8]
    static let outAttnLDM = [3, 4, 5, 6, 7, 8, 9, 10, 11]

    /// Exact UNet byte count of the checkpoint (preflight input).
    static func unetBytes(_ raw: [String: MLXArray]) -> Int64 {
        raw.filter { $0.key.hasPrefix(DM + ".") }.values.reduce(0) { $0 + Int64($1.nbytes) }
    }

    static func loadUNet(_ raw: [String: MLXArray], into unet: SDUNet) throws -> [LoRASite] {
        let m = MapBuilder(raw)
        try m.linear("time_embed.0", "\(DM).time_embed.0")
        try m.linear("time_embed.2", "\(DM).time_embed.2")
        try m.conv("in_conv", "\(DM).input_blocks.0.0")
        for (j, blk) in inResLDM.enumerated() {
            try m.resBlock("in_res.\(j)", "\(DM).input_blocks.\(blk).0",
                           ldmPath: "input_blocks.\(blk).0", hasSkip: false)
        }
        // in_skip parallel array: input blocks 4 (in_res 2) and 7 (in_res 4)
        try m.loraConv("in_skip.0", "\(DM).input_blocks.4.0.skip_connection",
                       ldmPath: "input_blocks.4.0.skip_connection", kernel: 1)
        try m.loraConv("in_skip.1", "\(DM).input_blocks.7.0.skip_connection",
                       ldmPath: "input_blocks.7.0.skip_connection", kernel: 1)
        for (j, blk) in inAttnLDM.enumerated() {
            try m.transformer("in_attn.\(j)", "\(DM).input_blocks.\(blk).1",
                              ldmPath: "input_blocks.\(blk).1")
        }
        for (j, blk) in [3, 6, 9].enumerated() {
            try m.conv("in_down.\(j)", "\(DM).input_blocks.\(blk).0.op")
        }
        try m.resBlock("mid_res_0", "\(DM).middle_block.0", ldmPath: "middle_block.0", hasSkip: false)
        try m.transformer("mid_attn", "\(DM).middle_block.1", ldmPath: "middle_block.1")
        try m.resBlock("mid_res_1", "\(DM).middle_block.2", ldmPath: "middle_block.2", hasSkip: false)
        for j in 0 ..< 12 {
            try m.resBlock("out_res.\(j)", "\(DM).output_blocks.\(j).0",
                           ldmPath: "output_blocks.\(j).0", hasSkip: true)
            try m.loraConv("out_skip.\(j)", "\(DM).output_blocks.\(j).0.skip_connection",
                           ldmPath: "output_blocks.\(j).0.skip_connection", kernel: 1)
        }
        for (j, blk) in outAttnLDM.enumerated() {
            try m.transformer("out_attn.\(j)", "\(DM).output_blocks.\(blk).1",
                              ldmPath: "output_blocks.\(blk).1")
        }
        for (j, blk) in [2, 5, 8].enumerated() {
            let elem = blk == 2 ? 1 : 2
            try m.conv("out_up.\(j)", "\(DM).output_blocks.\(blk).\(elem).conv")
        }
        try m.norm("out_norm", "\(DM).out.0")
        try m.conv("out_conv", "\(DM).out.2")
        try apply(m, to: unet, modulePrefix: DM)
        return m.sites
    }

    static func loadVAE(_ raw: [String: MLXArray], into vae: VAEEncoder) throws {
        let m = MapBuilder(raw)
        try m.conv("conv_in", "\(ENC).conv_in")
        let stageDims = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]
        for (idx, sd) in stageDims.enumerated() {
            let lp = "\(ENC).down.\(sd.0).block.\(sd.1)"
            let n = "res.\(idx)"
            try m.norm(n + ".norm1", lp + ".norm1")
            try m.conv(n + ".conv1", lp + ".conv1")
            try m.norm(n + ".norm2", lp + ".norm2")
            try m.conv(n + ".conv2", lp + ".conv2")
        }
        for s in 0 ..< 3 {
            try m.conv("down.\(s)", "\(ENC).down.\(s).downsample.conv")
        }
        try m.conv("shortcut.0", "\(ENC).down.1.block.0.nin_shortcut")
        try m.conv("shortcut.1", "\(ENC).down.2.block.0.nin_shortcut")
        for bn in ["block_1", "block_2"] {
            let key = bn == "block_1" ? "mid_res_1" : "mid_res_2"
            let lp = "\(ENC).mid.\(bn)"
            try m.norm(key + ".norm1", lp + ".norm1")
            try m.conv(key + ".conv1", lp + ".conv1")
            try m.norm(key + ".norm2", lp + ".norm2")
            try m.conv(key + ".conv2", lp + ".conv2")
        }
        let ap = "\(ENC).mid.attn_1"
        try m.norm("mid_norm", ap + ".norm")
        try m.conv("mid_q", ap + ".q")
        try m.conv("mid_k", ap + ".k")
        try m.conv("mid_v", ap + ".v")
        try m.conv("mid_proj", ap + ".proj_out")
        try m.norm("norm_out", "\(ENC).norm_out")
        try m.conv("conv_out", "\(ENC).conv_out")
        try m.conv("quant_conv", "first_stage_model.quant_conv")
        try apply(m, to: vae, modulePrefix: ENC)
    }

    static func loadCLIP(_ raw: [String: MLXArray], into clip: CLIPTextEncoder) throws {
        let m = MapBuilder(raw)
        m.out["token_embedding.weight"] = try m.take("\(TE).embeddings.token_embedding.weight")
        m.out["position_embedding.weight"] = try m.take("\(TE).embeddings.position_embedding.weight")
        for i in 0 ..< 12 {
            let lp = "\(TE).encoder.layers.\(i)"
            let n = "layers.\(i)"
            try m.norm(n + ".ln1", lp + ".layer_norm1")
            try m.linear(n + ".q", lp + ".self_attn.q_proj")
            try m.linear(n + ".k", lp + ".self_attn.k_proj")
            try m.linear(n + ".v", lp + ".self_attn.v_proj")
            try m.linear(n + ".out", lp + ".self_attn.out_proj")
            try m.norm(n + ".ln2", lp + ".layer_norm2")
            try m.linear(n + ".fc1", lp + ".mlp.fc1")
            try m.linear(n + ".fc2", lp + ".mlp.fc2")
        }
        try m.norm("final_ln", "\(TE).final_layer_norm")
        try apply(m, to: clip, modulePrefix: TE)
    }

    /// The contract: mapped keys == module parameter keys minus
    /// LoRA A/B (which are initialised, not loaded). Then update
    /// with shape verification.
    private static func apply(_ m: MapBuilder, to module: Module, modulePrefix: String) throws {
        let params = module.parameters().flattened()
        let paramKeys = Set(params.map { $0.0 })
        let loraKeys = paramKeys.filter { $0.hasSuffix(".lora_a") || $0.hasSuffix(".lora_b") }
        let expected = paramKeys.subtracting(loraKeys)
        let mapped = Set(m.out.keys)
        guard mapped == expected else {
            throw SDMapError.contractMismatch(
                missing: expected.subtracting(mapped).sorted(),
                unused: mapped.subtracting(expected).sorted())
        }
        try module.update(parameters: ModuleParameters.unflattened(m.out),
                          verify: [.noUnusedKeys, .shapeMismatch])
        module.train(false)
        eval(module.parameters())
    }
}
#endif
