//! Looped Qwen3.8-27B (`LoopedQwen38` v2) runtime inside the `qwen3_5` plugin:
//!
//!   prelude  layers 0..core_start-1     (run once, frozen)
//!   core     layers core_start..core_end-1 (run T times; pass 0 frozen, passes 1..T-1 with
//!            WorkspaceEntry + per-layer CrossPassMixer + pass-gated BF16 LoRA)
//!   coda     layers core_end..N-1       (run once; first `coda_lora_layers` with BF16 LoRA when T > 1)
//!
//! Each pass gets its own KV + GatedDeltaNet cache slots (`core_start + p * core_len + j`),
//! so `mlx-serve`'s continuous batching, prefix caching, and native BF16 MTP speculative
//! decoding work unmodified.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const bases = @import("../../sdk/bases/bases.zig");
const block = @import("../../sdk/bases/block.zig");
const run_mod = @import("../../sdk/bases/run.zig");
const log = @import("../../sdk/util/log.zig");
const ld = @import("../qwen3/load.zig");
const config = @import("config.zig");
const qwen35 = @import("plugin.zig");

const gpa = ld.gpa;
const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;
const Linear = ld.Linear;
const Lora = bases.blocks.linear.Lora;

const b = bases.blocks;
const Embed = b.embed.TableEmbed;
const Norm = b.norm.RmsNorm;
const Mixer = qwen35.Mixer;
const Mlp = b.mlp.GatedMlp;
const Seam = b.seam.AddNorm;
const Head = b.head.LmHead;
const DenseLayer = qwen35.Dense.Layer;

pub const WorkspacePass = struct {
    gs_eff: Array, // F32 [H] = tanh(g_state_base + g_state_pass[p_idx] + g_state_rem[rem_idx])
    gm_eff: Array, // F32 [H] = g_mix_base + g_mix_pass[p_idx] + g_mix_rem[rem_idx]
};

pub const WorkspaceEntry = struct {
    norm_s: Array, // F32 [H]
    norm_a: Array, // F32 [H]
    entry_a_t: Array, // F32 [2H, R]
    entry_b_t: Array, // F32 [R, H]
    passes: []WorkspacePass, // len = T - 1

    pub fn forward(ws: *const WorkspaceEntry, p_idx: usize, g: *Graph, anchor: Array, s_prev: Array) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(anchor);
        const af = try t.astype(anchor, .float32);
        const sf = try t.astype(s_prev, .float32);
        const ns = try t.rmsNorm(sf, ws.norm_s, 1e-5);
        const na = try t.rmsNorm(af, ws.norm_a, 1e-5);

        const axis: c_int = @as(c_int, @intCast(ops.shape(ns).len)) - 1;
        const eps = try t.scalar(1e-6, .float32);
        const src_rms = try t.sqrt(try t.add(try t.mean(try t.mul(ns, ns), axis, true), eps));
        const ref_rms = try t.sqrt(try t.add(try t.mean(try t.mul(af, af), axis, true), eps));
        const s_hat = try t.mul(ns, try t.div(ref_rms, src_rms));

        const cat = try t.concat(&.{ ns, na }, axis);
        const delta = try t.matmul(try t.matmul(cat, ws.entry_a_t), ws.entry_b_t);
        const ps = &ws.passes[p_idx];
        const out_f32 = try t.add(
            try t.add(af, try t.mul(ps.gs_eff, try t.sub(s_hat, af))),
            try t.mul(ps.gm_eff, delta),
        );
        return g.keep(try t.astype(out_f32, dt));
    }
};

pub const CrossPassMixer = struct {
    norm: Array, // F32 [H]
    mix_a_t: Array, // F32 [H, R]
    mix_b_t: Array, // F32 [R, H]
    one_plus_dk: Array, // F32 [H]
    g_eff: Array, // F32 [H]

    pub fn forward(m: *const CrossPassMixer, g: *Graph, x: Array, m_prev_f32: Array) !Array {
        var t = g.scope();
        defer t.deinit();
        const dt = ops.dtype(x);
        const u = try t.rmsNorm(m_prev_f32, m.norm, 1e-5);
        const delta = try t.matmul(try t.matmul(u, m.mix_a_t), m.mix_b_t);
        const xf = try t.astype(x, .float32);
        const out_f32 = try t.add(try t.mul(xf, m.one_plus_dk), try t.mul(m.g_eff, delta));
        return g.keep(try t.astype(out_f32, dt));
    }
};

pub const LoopedDense = struct {
    pub const batches_decode = block.allBatch(.{ Embed, Norm, Mixer, Mlp, Seam, Head });

    pub const Weights = struct {
        embed: Embed.Weights,
        prelude: []const DenseLayer,
        core_pass0: []const DenseLayer,
        core_extra: []const []const DenseLayer, // [T - 1][core_len]
        coda: []const DenseLayer,
        workspace_entry: ?WorkspaceEntry = null,
        mixers: []const []const CrossPassMixer = &.{}, // [T - 1][core_len]
        final_norm: Norm.Weights,
        head: Head.Weights,
        mtp_pre_norm: bool = true,
    };

    fn runLayer(
        L: *const DenseLayer,
        slot: u32,
        total_slots: usize,
        c: *Ctx,
        g: *Graph,
        run: *const run_mod.Run,
        h: *Array,
        carried: *?Array,
        next_norm: ?*const Norm.Weights,
    ) !void {
        var lg = g.scope();
        defer lg.deinit();
        c.g = &lg;
        c.layer = slot;
        const normed = carried.* orelse try Norm.forward(&L.input_norm, c, h.*);
        const mixed = try Mixer.forward(&L.mixer, c, normed);
        const mid = try Seam.mid(c, h.*, mixed, .{}, Norm, &L.post_norm);
        const m_out = try Mlp.forward(&L.mlp, c, mid.normed);
        const end = try Seam.end(c, mid.h, m_out, .{}, Norm, next_norm);

        c.g = g;
        const old_h = h.*;
        h.* = try g.keep(end.h);
        g.drop(old_h);
        if (carried.*) |old| g.drop(old);
        carried.* = if (end.normed) |n| try g.keep(n) else null;
        try run.capture(g, slot, h.*);
        try run.cadence(slot, total_slots, h.*);
    }

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: Array, run: run_mod.Run) !run_mod.Out {
        if (run.mode == .batched_rows and !batches_decode) return error.BatchedRowsUnsupported;
        var c = run.ctx(g, shared);
        var memo: block.Memo = .{ .g = g };
        c.memo = &memo;
        var h = try run.input(g, try Embed.forward(&w.embed, &c, ids), ids);

        const n_pre = w.prelude.len;
        const n_core = w.core_pass0.len;
        const n_extra = w.core_extra.len;
        const n_coda = w.coda.len;
        const total_slots = n_pre + (1 + n_extra) * n_core + n_coda;

        var carried: ?Array = null;
        var slot: u32 = 0;

        // 1. Prelude (layers 0..core_start-1); leave `next = null` on the last layer so `anchor = h` is exact.
        for (w.prelude, 0..) |*L, i| {
            const next: ?*const Norm.Weights = if (i + 1 < n_pre) &w.prelude[i + 1].input_norm else null;
            try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, next);
            slot += 1;
        }
        const anchor = try g.keep(h);
        defer g.drop(anchor);

        // 2. Core pass 0 (frozen, LoRA off); leave `next = null` on the last layer so `m_prev = h` is exact.
        for (w.core_pass0, 0..) |*L, i| {
            const next: ?*const Norm.Weights = if (i + 1 < n_core) &w.core_pass0[i + 1].input_norm else null;
            try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, next);
            slot += 1;
        }

        // 3. Extra core passes p = 1..T-1 (WorkspaceEntry + CrossPassMixer + pass-gated LoRA).
        if (n_extra > 0) {
            const ws = &(w.workspace_entry orelse return error.MissingWeight);
            var m_prev = try g.keep(h);
            defer g.drop(m_prev);
            for (0..n_extra) |p_idx| {
                const h_in = try ws.forward(p_idx, g, anchor, m_prev);
                g.drop(h);
                h = h_in;
                if (carried) |old| {
                    g.drop(old);
                    carried = null;
                }
                const m_prev_f32 = try g.astype(m_prev, .float32);
                defer g.drop(m_prev_f32);
                const pass_layers = w.core_extra[p_idx];
                const pass_mixers = w.mixers[p_idx];
                for (pass_layers, 0..) |*L, j| {
                    const h_mix = try pass_mixers[j].forward(g, h, m_prev_f32);
                    g.drop(h);
                    h = h_mix;
                    try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, null);
                    slot += 1;
                }
                const old_mp = m_prev;
                m_prev = try g.keep(h);
                g.drop(old_mp);
            }
        }

        // 4. Coda (layers core_end..N-1); leave `next = null` on the last layer so pre-norm `h` is preserved for MTP.
        for (w.coda, 0..) |*L, i| {
            const next: ?*const Norm.Weights = if (i + 1 < n_coda) &w.coda[i + 1].input_norm else null;
            try runLayer(L, slot, total_slots, &c, g, &run, &h, &carried, next);
            slot += 1;
        }

        c.g = g;
        const final = carried orelse try Norm.forward(&w.final_norm, &c, h);
        var out = try run.finish(g, &c, final, Head, &w.head);
        if (run.want_hidden and w.mtp_pre_norm) {
            out.hidden = h;
        }
        return out;
    }
};

pub const Body = struct {
    base: bases.Model(LoopedDense),
    prelude: []DenseLayer,
    core_pass0: []DenseLayer,
    core_extra: [][]DenseLayer,
    coda: []DenseLayer,
    ws_passes: []WorkspacePass,
    mixers: [][]CrossPassMixer,

    pub fn deinit(d: *Body) void {
        for (d.core_extra) |sl| gpa.free(sl);
        gpa.free(d.core_extra);
        for (d.mixers) |sl| gpa.free(sl);
        gpa.free(d.mixers);
        gpa.free(d.ws_passes);
        gpa.free(d.prelude);
        gpa.free(d.core_pass0);
        gpa.free(d.coda);
        d.base.shared.deinit();
    }
};

fn sliceRow(g: *Graph, arr: Array, idx: usize) !Array {
    const sh = ops.shape(arr);
    const i: c_int = @intCast(idx);
    const sl = try g.sliceAxis(arr, 0, i, i + 1);
    return g.reshape(sl, &.{sh[1]});
}

fn transpose2d(g: *Graph, arr: Array) !Array {
    return g.contiguous(try g.transpose(arr, &.{ 1, 0 }));
}

fn loadLora(
    owned: *ld.Owned,
    r: *ld.Reader,
    g: *Graph,
    eval_list: *std.ArrayList(Array),
    key_prefix: []const u8,
    alpha: f32,
    p_idx: ?usize,
    rem_idx: ?usize,
    act: ops.Dtype,
) !?Lora {
    var kb: [256]u8 = undefined;
    const ka = try std.fmt.bufPrint(&kb, "{s}.lora_a", .{key_prefix});
    if (!r.has(ka)) return null;
    const raw_a = try g.adopt(try r.need(ka));
    const kb_str = try std.fmt.bufPrint(&kb, "{s}.lora_b", .{key_prefix});
    const raw_b = try g.adopt(try r.need(kb_str));

    const sa = ops.shape(raw_a); // [rank, in]
    const rank_f: f32 = @floatFromInt(sa[0]);
    const scale: f32 = if (alpha > 0.0 and rank_f > 0.0) alpha / rank_f else 1.0;

    var b_f32 = try g.mulScalar(try g.astype(raw_b, .float32), scale);
    if (p_idx != null and rem_idx != null) {
        const kp = try std.fmt.bufPrint(&kb, "{s}.pass_delta", .{key_prefix});
        const kr = try std.fmt.bufPrint(&kb, "{s}.rem_delta", .{key_prefix});
        if (r.has(kp) and r.has(kr)) {
            const pd = try g.adopt(try r.need(kp));
            const rd = try g.adopt(try r.need(kr));
            const g_p = try sliceRow(g, pd, p_idx.?);
            const g_r = try sliceRow(g, rd, rem_idx.?);
            const gate = try g.add(try g.addScalar(g_p, 1.0), g_r); // [rank]
            b_f32 = try g.mul(b_f32, gate); // [out, rank] * [rank]
        }
    }

    const a_t = g.escape(try transpose2d(g, try g.astype(raw_a, act)));
    errdefer _ = mlx.mlx_array_free(a_t);
    const b_t = g.escape(try transpose2d(g, try g.astype(b_f32, act)));
    errdefer _ = mlx.mlx_array_free(b_t);
    try owned.own(a_t);
    try owned.own(b_t);
    try eval_list.append(gpa, a_t);
    try eval_list.append(gpa, b_t);
    return .{ .a_t = a_t, .b_t = b_t };
}

fn attachLayerLora(
    L: *DenseLayer,
    owned: *ld.Owned,
    r: *ld.Reader,
    g: *Graph,
    eval_list: *std.ArrayList(Array),
    prefix: []const u8,
    alpha: f32,
    p_idx: ?usize,
    rem_idx: ?usize,
    act: ops.Dtype,
) !void {
    var pb: [256]u8 = undefined;
    switch (L.mixer) {
        .first => |*gd| {
            // Disable joined input projection so per-projection LoRA executes cleanly.
            gd.in = .{};
            gd.qkv.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.in_proj_qkv", .{prefix}), alpha, p_idx, rem_idx, act);
            gd.a.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.in_proj_a", .{prefix}), alpha, p_idx, rem_idx, act);
            gd.b.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.in_proj_b", .{prefix}), alpha, p_idx, rem_idx, act);
            gd.out.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.linear_attn.out_proj", .{prefix}), alpha, p_idx, rem_idx, act);
        },
        .second => |*at| {
            // Disable joined qkv and decode side-copies so LoRA is never bypassed.
            at.qkv = .{};
            at.q.dq = .{};
            at.k.dq = .{};
            at.v.dq = .{};
            at.o.dq = .{};
            at.q.lin.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.q_proj", .{prefix}), alpha, p_idx, rem_idx, act);
            at.k.lin.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.k_proj", .{prefix}), alpha, p_idx, rem_idx, act);
            at.v.lin.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.v_proj", .{prefix}), alpha, p_idx, rem_idx, act);
            at.o.lin.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.self_attn.o_proj", .{prefix}), alpha, p_idx, rem_idx, act);
        },
    }
    L.mlp.gu = .{};
    L.mlp.up.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.mlp.up_proj", .{prefix}), alpha, p_idx, rem_idx, act);
    L.mlp.down.lora = try loadLora(owned, r, g, eval_list, try std.fmt.bufPrint(&pb, "{s}.mlp.down_proj", .{prefix}), alpha, p_idx, rem_idx, act);
}

pub fn load(
    m: *qwen35.Loaded,
    r: *ld.Reader,
    c: *const config.Config,
    shared: bases.Shared,
    placeholders: abi.PlaceholderIds,
    s: mlx.mlx_stream,
) !Body {
    const lp = c.loop;
    const n_pre: usize = lp.core_start;
    const n_core: usize = lp.core_end - lp.core_start;
    const n_coda: usize = c.num_hidden_layers - lp.core_end;
    const n_extra: usize = lp.num_passes - 1;
    const act: ops.Dtype = .bfloat16;

    const prelude = try gpa.alloc(DenseLayer, n_pre);
    errdefer gpa.free(prelude);
    for (prelude, 0..) |*L, i| {
        try qwen35.layerCommon(qwen35.Dense, m, r, c, L, @intCast(i), s);
        L.mlp = try qwen35.denseMlp(m, r, c, i, s);
    }

    const core_pass0 = try gpa.alloc(DenseLayer, n_core);
    errdefer gpa.free(core_pass0);
    for (core_pass0, 0..) |*L, j| {
        const phys = n_pre + j;
        try qwen35.layerCommon(qwen35.Dense, m, r, c, L, @intCast(phys), s);
        L.mlp = try qwen35.denseMlp(m, r, c, phys, s);
    }

    const coda = try gpa.alloc(DenseLayer, n_coda);
    errdefer gpa.free(coda);
    for (coda, 0..) |*L, k| {
        const phys = lp.core_end + k;
        try qwen35.layerCommon(qwen35.Dense, m, r, c, L, @intCast(phys), s);
        L.mlp = try qwen35.denseMlp(m, r, c, phys, s);
    }

    var eval_list: std.ArrayList(Array) = .empty;
    defer eval_list.deinit(gpa);
    var g = Graph.init(gpa, s);
    defer g.deinit();

    var core_extra = try gpa.alloc([]DenseLayer, n_extra);
    @memset(core_extra, &.{});
    errdefer {
        for (core_extra) |sl| gpa.free(sl);
        gpa.free(core_extra);
    }

    var mixers = try gpa.alloc([]CrossPassMixer, n_extra);
    @memset(mixers, &.{});
    errdefer {
        for (mixers) |sl| gpa.free(sl);
        gpa.free(mixers);
    }

    var ws_passes = try gpa.alloc(WorkspacePass, n_extra);
    errdefer gpa.free(ws_passes);
    var ws_entry: ?WorkspaceEntry = null;

    if (n_extra > 0) {
        // Load WorkspaceEntry
        const ws_ns = g.escape(try g.astype(try g.adopt(try r.need("workspace_entry.norm_s.weight")), .float32));
        try m.owned.own(ws_ns);
        try eval_list.append(gpa, ws_ns);
        const ws_na = g.escape(try g.astype(try g.adopt(try r.need("workspace_entry.norm_a.weight")), .float32));
        try m.owned.own(ws_na);
        try eval_list.append(gpa, ws_na);
        const ws_ea = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need("workspace_entry.entry_a")), .float32)));
        try m.owned.own(ws_ea);
        try eval_list.append(gpa, ws_ea);
        const ws_eb = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need("workspace_entry.entry_b")), .float32)));
        try m.owned.own(ws_eb);
        try eval_list.append(gpa, ws_eb);

        const g_sb = try g.astype(try g.adopt(try r.need("workspace_entry.g_state_base")), .float32);
        const g_sp = try g.astype(try g.adopt(try r.need("workspace_entry.g_state_pass")), .float32);
        const g_sr = try g.astype(try g.adopt(try r.need("workspace_entry.g_state_rem")), .float32);
        const g_mb = try g.astype(try g.adopt(try r.need("workspace_entry.g_mix_base")), .float32);
        const g_mp = try g.astype(try g.adopt(try r.need("workspace_entry.g_mix_pass")), .float32);
        const g_mr = try g.astype(try g.adopt(try r.need("workspace_entry.g_mix_rem")), .float32);

        for (0..n_extra) |p_idx| {
            const rem_idx = n_extra - 1 - p_idx;
            const gs = g.escape(try g.tanh(try g.add(try g.add(g_sb, try sliceRow(&g, g_sp, p_idx)), try sliceRow(&g, g_sr, rem_idx))));
            const gm = g.escape(try g.add(try g.add(g_mb, try sliceRow(&g, g_mp, p_idx)), try sliceRow(&g, g_mr, rem_idx)));
            try m.owned.own(gs);
            try m.owned.own(gm);
            try eval_list.append(gpa, gs);
            try eval_list.append(gpa, gm);
            ws_passes[p_idx] = .{ .gs_eff = gs, .gm_eff = gm };
        }
        ws_entry = .{
            .norm_s = ws_ns,
            .norm_a = ws_na,
            .entry_a_t = ws_ea,
            .entry_b_t = ws_eb,
            .passes = ws_passes,
        };

        // Load CrossPassMixers & per-pass LoRA-wrapped core layers (sharing frozen base weights)
        var kb: [256]u8 = undefined;
        for (0..n_extra) |p_idx| {
            core_extra[p_idx] = try gpa.alloc(DenseLayer, n_core);
            mixers[p_idx] = try gpa.alloc(CrossPassMixer, n_core);
        }

        for (0..n_core) |j| {
            const mn = g.escape(try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.norm.weight", .{j}))), .float32));
            const ma = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.mix_a", .{j}))), .float32)));
            const mb = g.escape(try transpose2d(&g, try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.mix_b", .{j}))), .float32)));
            try m.owned.own(mn);
            try m.owned.own(ma);
            try m.owned.own(mb);
            try eval_list.append(gpa, mn);
            try eval_list.append(gpa, ma);
            try eval_list.append(gpa, mb);

            const dk_b = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.delta_kappa", .{j}))), .float32);
            const dk_p = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.dkappa_pass", .{j}))), .float32);
            const dk_r = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.dkappa_rem", .{j}))), .float32);
            const gm_b = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.gamma", .{j}))), .float32);
            const gm_p = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.gamma_pass", .{j}))), .float32);
            const gm_r = try g.astype(try g.adopt(try r.need(try std.fmt.bufPrint(&kb, "core_steps.{d}.mixer.gamma_rem", .{j}))), .float32);

            for (0..n_extra) |p_idx| {
                const rem_idx = n_extra - 1 - p_idx;
                const one_dk = g.escape(try g.addScalar(try g.add(try g.add(dk_b, try sliceRow(&g, dk_p, p_idx)), try sliceRow(&g, dk_r, rem_idx)), 1.0));
                const g_eff = g.escape(try g.add(try g.add(gm_b, try sliceRow(&g, gm_p, p_idx)), try sliceRow(&g, gm_r, rem_idx)));
                try m.owned.own(one_dk);
                try m.owned.own(g_eff);
                try eval_list.append(gpa, one_dk);
                try eval_list.append(gpa, g_eff);
                mixers[p_idx][j] = .{
                    .norm = mn,
                    .mix_a_t = ma,
                    .mix_b_t = mb,
                    .one_plus_dk = one_dk,
                    .g_eff = g_eff,
                };

                // Shallow copy frozen base layer weights (zero weight duplication!), attach pass LoRA
                core_extra[p_idx][j] = core_pass0[j];
                const pfx = try std.fmt.bufPrint(&kb, "core_steps.{d}.layer", .{j});
                try attachLayerLora(&core_extra[p_idx][j], &m.owned, r, &g, &eval_list, pfx, lp.lora_alpha, p_idx, rem_idx, act);
            }
        }

        // Attach Coda LoRAs (only active when T > 1)
        const n_coda_lora = @min(lp.coda_lora_layers, n_coda);
        for (0..n_coda_lora) |k| {
            const pfx = try std.fmt.bufPrint(&kb, "coda.{d}", .{k});
            try attachLayerLora(&coda[k], &m.owned, r, &g, &eval_list, pfx, lp.lora_alpha, null, null, act);
        }

        if (eval_list.items.len > 0) {
            try ops.evalMany(eval_list.items);
        }
    }

    var nb: [256]u8 = undefined;
    const embed = try r.tableAt(try r.name(&nb, "embed_tokens", .{}), c.hidden_size);
    try m.owned.linear(embed);
    const final_norm = try r.need(try r.name(&nb, "norm.weight", .{}));
    try m.owned.own(final_norm);
    const head = try r.head(&m.owned, embed, c.hidden_size, c.tie_word_embeddings);

    log.info("[qwen3_5] loaded LoopedQwen38: T={d}, core={d}..{d}, cache_slots={d}, mtp_pre_norm={}\n", .{
        lp.num_passes, lp.core_start, lp.core_end, c.cacheLayers(), lp.mtp_pre_norm,
    });

    return .{
        .base = .{
            .weights = .{
                .embed = .{ .table = embed, .hidden = @intCast(c.hidden_size), .act = act },
                .prelude = prelude,
                .core_pass0 = core_pass0,
                .core_extra = core_extra,
                .coda = coda,
                .workspace_entry = ws_entry,
                .mixers = mixers,
                .final_norm = final_norm,
                .head = head,
                .mtp_pre_norm = lp.mtp_pre_norm,
            },
            .shared = shared,
            .a = gpa,
            .s = s,
            .placeholders = placeholders,
            .row_exact = .off,
        },
        .prelude = prelude,
        .core_pass0 = core_pass0,
        .core_extra = core_extra,
        .coda = coda,
        .ws_passes = ws_passes,
        .mixers = mixers,
    };
}
