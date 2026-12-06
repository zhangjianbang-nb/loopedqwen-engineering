"""Apply the LoopedQwen38 v2 plugin patches to ~/experiments/loopedqwen/mlx-serve."""
from pathlib import Path
import sys

root = Path(sys.argv[1])


def patch(rel: str, old: str, new: str) -> None:
    p = root / rel
    txt = p.read_text()
    if new in txt:
        print(f"already patched: {rel}")
        return
    assert old in txt, f"target not found in {rel}:\n{old[:200]}"
    assert txt.count(old) == 1, f"target not unique in {rel}"
    p.write_text(txt.replace(old, new, 1))
    print(f"patched: {rel}")


# 1. src/sdk/bases/blocks/linear.zig
patch(
    "src/sdk/bases/blocks/linear.zig",
    """    /// A projection an outside quant plugin loaded (`sdk/quant/outside_model.zig`): its table runs the matmul. `w` is
    /// then the plugin's first array, so a presence check holds; `s` stays unset.
    ext: ?outside.Weight = null,

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.bias.ctx == null) return g.adopt(try l.matmul(g, x));
        var t = g.scope();
        defer t.deinit();
        return g.keep(try t.add(try t.adopt(try l.matmul(g, x)), l.bias));
    }""",
    """    /// A projection an outside quant plugin loaded (`sdk/quant/outside_model.zig`): its table runs the matmul. `w` is
    /// then the plugin's first array, so a presence check holds; `s` stays unset.
    ext: ?outside.Weight = null,
    /// Optional pre-transposed BF16 LoRA adapter (`x @ a_t @ b_t`) added to the base projection.
    lora: ?Lora = null,

    pub fn forwardBase(l: *const Linear, g: *Graph, x: Array) !Array {
        if (l.bias.ctx == null) return g.adopt(try l.matmul(g, x));
        var t = g.scope();
        defer t.deinit();
        return g.keep(try t.add(try t.adopt(try l.matmul(g, x)), l.bias));
    }

    pub fn applyLora(l: *const Linear, g: *Graph, x: Array, y: Array) !Array {
        const lr = l.lora orelse return y;
        var t = g.scope();
        defer t.deinit();
        const h = try t.matmul(x, lr.a_t);
        const delta = try t.matmul(h, lr.b_t);
        return g.keep(try t.add(y, delta));
    }

    pub fn forward(l: *const Linear, g: *Graph, x: Array) !Array {
        const y = try l.forwardBase(g, x);
        return l.applyLora(g, x, y);
    }""",
)

patch(
    "src/sdk/bases/blocks/linear.zig",
    """const Array = ops.Array;
const Graph = ops.Graph;

/// `x @ w^T` (+ an additive `bias`). A dense `w` is stored pre-transposed `[in, out]` with null scales.
pub const Linear = struct {""",
    """const Array = ops.Array;
const Graph = ops.Graph;

/// Optional low-rank additive adapter (`x @ a_t @ b_t`), pre-cast & transposed in activation dtype.
pub const Lora = struct {
    a_t: Array = .{},
    b_t: Array = .{},
};

/// `x @ w^T` (+ an additive `bias`). A dense `w` is stored pre-transposed `[in, out]` with null scales.
pub const Linear = struct {""",
)

patch(
    "src/sdk/bases/blocks/linear.zig",
    """        const y = try g.adopt(try eachRows(x, l.exactRows(), g.s, Call{ .l = l, .g = g }, Call.run));
        return if (l.bias.ctx == null) y else g.add(y, l.bias);""",
    """        const y0 = try g.adopt(try eachRows(x, l.exactRows(), g.s, Call{ .l = l, .g = g }, Call.run));
        const y = if (l.bias.ctx == null) y0 else try g.add(y0, l.bias);
        return l.applyLora(g, x, y);""",
)

# 2. src/sdk/bases/blocks/row_exact.zig
patch(
    "src/sdk/bases/blocks/row_exact.zig",
    """pub fn linear(lane: Lane, g: *Graph, l: *const Linear, x: Array) !Array {
    if (lane != .off and l.mode == .affine and l.bias.ctx == null) {
        if (try qmm(lane, x, l, g.s)) |y| return g.adopt(y);
    }
    return l.forward(g, x);
}""",
    """pub fn linear(lane: Lane, g: *Graph, l: *const Linear, x: Array) !Array {
    if (lane != .off and l.mode == .affine and l.bias.ctx == null) {
        if (try qmm(lane, x, l, g.s)) |y| return l.applyLora(g, x, try g.adopt(y));
    }
    return l.forward(g, x);
}""",
)

# 3. src/plugins/qwen3_5/config.zig
patch(
    "src/plugins/qwen3_5/config.zig",
    """    /// The M-RoPE spectrum (`Parsed.mrope.inv_freq`) of a pack with an image tower; empty without one.
    inv_freq: []f64 = &.{},

    pub fn moe(c: *const Config) bool {""",
    """    /// The M-RoPE spectrum (`Parsed.mrope.inv_freq`) of a pack with an image tower; empty without one.
    inv_freq: []f64 = &.{},
    /// Optional LoopedQwen38 recurrent-depth configuration (`config.json["looped_qwen"]`).
    loop: Loop = .{},

    pub const Loop = struct {
        enabled: bool = false,
        core_start: u32 = 24,
        core_end: u32 = 40,
        num_passes: u32 = 1,
        lora_alpha: f32 = 32.0,
        coda_lora_layers: u32 = 12,
        mtp_pre_norm: bool = true,
    };

    /// Total logical cache slots (equals `num_hidden_layers` when not looped).
    pub fn cacheLayers(c: *const Config) u32 {
        if (!c.loop.enabled) return c.num_hidden_layers;
        return c.loop.core_start + c.loop.num_passes * (c.loop.core_end - c.loop.core_start) + (c.num_hidden_layers - c.loop.core_end);
    }

    pub fn moe(c: *const Config) bool {""",
)

patch(
    "src/plugins/qwen3_5/config.zig",
    """    if (prism) {
        c.hadamard_block = hadamardBlock(root) orelse return unsupported("modules without one shared rotation block");
        // The format refuses rotated expert banks.
        if (c.moe()) return unsupported("a routed-expert Hadamard pack");
    }

    // Qwen3-Next decodes serial:""",
    """    if (prism) {
        c.hadamard_block = hadamardBlock(root) orelse return unsupported("modules without one shared rotation block");
        // The format refuses rotated expert banks.
        if (c.moe()) return unsupported("a routed-expert Hadamard pack");
    }
    if (field(root, "looped_qwen")) |lv| {
        if (lv != .object) return unsupported("looped_qwen must be an object");
        if (c.moe() or next or prism) return unsupported("looped_qwen only supports dense qwen3_5");
        const lo = lv.object;
        c.loop.enabled = true;
        c.loop.core_start = int(field(lo, "core_start")) orelse 24;
        c.loop.core_end = int(field(lo, "core_end")) orelse 40;
        c.loop.num_passes = int(field(lo, "num_passes")) orelse 2;
        c.loop.lora_alpha = @floatCast(float(field(lo, "lora_alpha")) orelse 32.0);
        c.loop.coda_lora_layers = int(field(lo, "coda_lora_layers")) orelse 12;
        if (q3.boolean(field(lo, "mtp_pre_norm"))) |mp| c.loop.mtp_pre_norm = mp;
        if (c.loop.core_start == 0 or c.loop.core_start >= c.loop.core_end or c.loop.core_end >= c.num_hidden_layers or
            c.loop.core_start % c.full_attention_interval != 0 or c.loop.core_end % c.full_attention_interval != 0 or
            c.loop.num_passes == 0 or c.loop.num_passes > 8)
            return unsupported("looped_qwen dimensions out of range");
    }

    // Qwen3-Next decodes serial:""",
)

patch(
    "src/plugins/qwen3_5/config.zig",
    """    const dense = !next and !prism and !c.moe();
    const exact = dense and c.quant.bits > 0 and c.quant.mode == .affine;
    var p: abi.Parsed = .{ .caps = .{ .batches_decode = !next and c.rope != .dynamic, .moe = c.moe(), .exact_resumed = true, .dflash_capture = true, .exact_drafted = exact, .spec_tree = dense and c.rope != .dynamic, .ane_prefill = !next and !prism, .merged_state = true, .experts_stream = c.moe() } };""",
    """    const dense = !next and !prism and !c.moe() and !c.loop.enabled;
    const exact = dense and c.quant.bits > 0 and c.quant.mode == .affine;
    var p: abi.Parsed = .{ .caps = .{ .batches_decode = !next and c.rope != .dynamic, .moe = c.moe(), .exact_resumed = true, .dflash_capture = !c.loop.enabled, .exact_drafted = exact, .spec_tree = dense and c.rope != .dynamic, .ane_prefill = !next and !prism and !c.loop.enabled, .merged_state = true, .experts_stream = c.moe() } };""",
)

patch(
    "src/plugins/qwen3_5/config.zig",
    """        .num_hidden_layers = c.num_hidden_layers,""",
    """        .num_hidden_layers = c.cacheLayers(),""",
)

patch(
    "src/plugins/qwen3_5/config.zig",
    """    p.cache.ssm_state = .{ .entries = c.num_hidden_layers, .dtype = if (prism) .f32 else .bf16, .checkpoint_bytes = checkpointBytes(&c) };""",
    """    p.cache.ssm_state = .{ .entries = c.cacheLayers(), .dtype = if (prism) .f32 else .bf16, .checkpoint_bytes = checkpointBytes(&c) };""",
)

patch(
    "src/plugins/qwen3_5/config.zig",
    """fn checkpointBytes(c: *const Config) u64 {
    var linear: u64 = 0;
    for (0..c.num_hidden_layers) |i| {""",
    """fn checkpointBytes(c: *const Config) u64 {
    var linear: u64 = 0;
    for (0..c.cacheLayers()) |i| {""",
)

patch(
    "src/plugins/qwen3_5/config.zig",
    """pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.num_hidden_layers, cap);""",
    """pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    if (span != null) return 0;
    const c = of(p);
    const n = @min(c.cacheLayers(), cap);""",
)

# 4. src/plugins/qwen3_5/plugin.zig
patch(
    "src/plugins/qwen3_5/plugin.zig",
    """pub const config = @import("config.zig");
const mtp = @import("mtp.zig");""",
    """pub const config = @import("config.zig");
const mtp = @import("mtp.zig");
const looped = @import("looped.zig");""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """        dense: struct { base: bases.Model(Dense), layers: []Dense.Layer },
        moe: struct { base: bases.Model(Moe), layers: []Moe.Layer },
        prism: struct { base: bases.Model(Prism), layers: []Prism.Layer },
    } = .none,""",
    """        dense: struct { base: bases.Model(Dense), layers: []Dense.Layer },
        moe: struct { base: bases.Model(Moe), layers: []Moe.Layer },
        prism: struct { base: bases.Model(Prism), layers: []Prism.Layer },
        looped: looped.Body,
    } = .none,""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """        switch (m.body) {
            .none => {},
            inline .dense, .moe, .prism => |*d| {
                gpa.free(d.layers);
                d.base.shared.deinit();
            },
        }""",
    """        switch (m.body) {
            .none => {},
            .looped => |*lp| lp.deinit(),
            inline .dense, .moe, .prism => |*d| {
                gpa.free(d.layers);
                d.base.shared.deinit();
            },
        }""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """    } else if (rotated) {
        m.body = .{ .prism = .{ .base = .{ .weights = undefined, .shared = shared, .a = gpa, .s = s, .placeholders = ctx.parsed.placeholder_ids }, .layers = try gpa.alloc(Prism.Layer, c.num_hidden_layers) } };""",
    """    } else if (c.loop.enabled) {
        m.body = .{ .looped = try looped.load(m, &r, c, shared, ctx.parsed.placeholder_ids, s) };
    } else if (rotated) {
        m.body = .{ .prism = .{ .base = .{ .weights = undefined, .shared = shared, .a = gpa, .s = s, .placeholders = ctx.parsed.placeholder_ids }, .layers = try gpa.alloc(Prism.Layer, c.num_hidden_layers) } };""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """fn denseMlp(m: *Loaded, r: *ld.Reader, c: *const config.Config, i: usize, s: mlx.mlx_stream) !b.mlp.GatedMlp.Weights {""",
    """pub fn denseMlp(m: *Loaded, r: *ld.Reader, c: *const config.Config, i: usize, s: mlx.mlx_stream) !b.mlp.GatedMlp.Weights {""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """fn layerCommon(comptime D: type, m: *Loaded, r: *ld.Reader, c: *const config.Config, L: *D.Layer, i: u32, s: mlx.mlx_stream) !void {""",
    """pub fn layerCommon(comptime D: type, m: *Loaded, r: *ld.Reader, c: *const config.Config, L: *D.Layer, i: u32, s: mlx.mlx_stream) !void {""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """        inline .dense, .moe, .prism => |*d| ld.trunkWeight(switch (which) {
            .embed => &d.base.weights.embed.table,
            .head => &d.base.weights.head,
        }, out),""",
    """        inline .dense, .moe, .prism, .looped => |*d| ld.trunkWeight(switch (which) {
            .embed => &d.base.weights.embed.table,
            .head => &d.base.weights.head,
        }, out),""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """    const l: *const Linear = switch (m.body) {
        .none => return Verdict.refuse(.failed, "qwen3_5: not loaded"),""",
    """    const l: *const Linear = switch (m.body) {
        .none => return Verdict.refuse(.failed, "qwen3_5: not loaded"),
        .looped => return none,""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """        inline .dense, .moe, .prism => |*d| &d.base.weights.embed.table,""",
    """        inline .dense, .moe, .prism, .looped => |*d| &d.base.weights.embed.table,""",
)

patch(
    "src/plugins/qwen3_5/plugin.zig",
    """        .dense => |*d| run_mod.tableForward(Dense, &d.base, f, out),
        .moe => |*e| run_mod.tableForward(Moe, &e.base, f, out),
        .prism => |*d| run_mod.tableForward(Prism, &d.base, f, out),""",
    """        .dense => |*d| run_mod.tableForward(Dense, &d.base, f, out),
        .moe => |*e| run_mod.tableForward(Moe, &e.base, f, out),
        .prism => |*d| run_mod.tableForward(Prism, &d.base, f, out),
        .looped => |*lp| run_mod.tableForward(looped.LoopedDense, &lp.base, f, out),""",
)

patch(
    "src/sdk/config/model.zig",
    """    if (binding) |b| if (std.mem.eql(u8, config.model_type, "unknown")) {
        config.deinit(allocator);
        return plugin_config.adapted(b);
    };""",
    """    if (binding) |b| if (std.mem.eql(u8, config.model_type, "unknown")) {
        config.deinit(allocator);
        return plugin_config.adapted(b);
    };
    if (binding) |b| if (b.parsed.shell.num_hidden_layers != config.num_hidden_layers) {
        config.num_hidden_layers = b.parsed.shell.num_hidden_layers;
        plugin_config.applyLayout(&config, b.table, &b.parsed);
    };""",
)

print("ALL PATCHES APPLIED CLEANLY")
