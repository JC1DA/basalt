#include "common.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

bool hc8_table_has(const std::string& name, int rows, int cols) { return basalt::core::hc8_find(name, rows, cols) != nullptr; }

const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads) {
    const Hc8Copy* c = hc8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = basalt::kernels::hc8_register(w, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) return key;
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t nq = (uint64_t) rows * cols, ns = (uint64_t) rows * c->srow * 2;
    for (const auto& [from, to, n] : {std::make_tuple((const uint8_t*) c->q(), (void*) q, nq),
                                      std::make_tuple((const uint8_t*) c->s(), (void*) s, ns)}) {
        LoadItem it;   // from the table in RAM, in the start's pass
        it.from = from;
        it.bytes = n;
        it.dev = to;
        it.device = dev;
        reads.add(it);
    }
    return key;
}

namespace {
// a copy's bytes on a device: the codes, padded to 256 bytes, then the BF16 row scales
uint64_t fp8_codes_room(const HcFp8Copy& c) { return ((uint64_t) c.rows * c.cols + 255) & ~255ull; }
uint64_t fp8_room(const HcFp8Copy& c) { return fp8_codes_room(c) + (((uint64_t) c.rows * 2 + 255) & ~255ull); }
// an 8-bit copy's bytes: the codes, then one f16 per 32 values of a row, a row's scales padded to 8 (hc8's layout)
uint64_t hc8_room(int rows, int cols) {
    const uint64_t srow = (((uint64_t) cols / 32) + 7) & ~7ull;
    return (uint64_t) rows * cols + (uint64_t) rows * srow * 2;
}
// what the card holds for one FP8 copy: its rows, or the 8-bit copy of them on a build with no FP8 multiply
uint64_t held_room(const HcFp8Copy& c) { return hc_fp8_widened() ? hc8_room(c.rows, c.cols) : fp8_room(c); }
// the copies a card's table holds: the layers [lb, le) and every matrix outside the layers but the draft layer's
bool fp8_held(const std::string& name, int64_t lb, int64_t le) {
    if (name.rfind("mtp.", 0) == 0) return false;
    if (name.rfind("blk.", 0) != 0) return true;
    const int64_t l = std::atoll(name.c_str() + 4);
    return l >= lb && l < le;
}
// the 8-bit copies a widened load makes from the pack's FP8 rows, in host memory: the start's items copy them to the
// card, and they stay as long as the pack's own hc8 section's copies do
struct WidenedCopy {
    std::vector<uint8_t> q;   // [rows][cols] int8
    std::vector<uint8_t> s;   // [rows][srow] f16
};
std::map<std::string, WidenedCopy>& widened_copies() {
    static std::map<std::string, WidenedCopy> m;
    return m;
}

/// The copy's FP8 values as an 8-bit copy: every E4M3 code decoded and multiplied by its row's BF16 scale, then one
/// f16 scale per 32 consecutive values (amax / 127) and q = rint(x / s) clamped to +-127 - the rounding of
/// hc8_quant_kernel and of tools/convert/hc8.py.  The FP8 bytes are read here, off the plan's way, a row at a time.
const WidenedCopy* widen_copy(const std::string& name, const HcFp8Copy& c, std::string& err) {
    auto& all = widened_copies();
    if (const auto seen = all.find(name); seen != all.end()) return &seen->second;
    const uint64_t n = (uint64_t) c.rows * c.cols, gpr = (uint64_t) c.cols / 32, srow = (gpr + 7) & ~7ull;
    std::vector<uint8_t> codes(n), row_scales((size_t) c.rows * 2);
    const FileRange file(c.path);
    if (!read_range_at(file, c.codes, codes.data(), n, err) ||
        !read_range_at(file, c.scales, row_scales.data(), (uint64_t) c.rows * 2, err))
        return nullptr;
    WidenedCopy out;
    out.q.resize(n);
    out.s.assign((size_t) c.rows * srow * 2, 0);
    int8_t* q = (int8_t*) out.q.data();
    uint16_t* sc = (uint16_t*) out.s.data();
    for (uint32_t r = 0; r < c.rows; ++r) {
        uint16_t sb = 0;
        std::memcpy(&sb, &row_scales[(size_t) r * 2], 2);
        const float rs = basalt::kernels::f32_from_bf16(sb);
        for (uint64_t g = 0; g < gpr; ++g) {
            float x[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                x[i] = f32_from_e4m3(codes[(size_t) r * c.cols + g * 32 + i]) * rs;
                amax = std::max(amax, std::fabs(x[i]));
            }
            const uint16_t sh = basalt::kernels::f16_from_f32(amax / 127.0f);
            const float s = basalt::kernels::f32_from_f16(sh);
            sc[r * srow + g] = sh;
            for (int i = 0; i < 32; ++i)
                q[(size_t) r * c.cols + g * 32 + i] =
                    s > 0.0f ? (int8_t) std::fmin(127.0f, std::fmax(-127.0f, std::rint(x[i] / s))) : (int8_t) 0;
        }
    }
    return &all.emplace(name, std::move(out)).first->second;
}

/// The 8-bit copy of one FP8 matrix, registered as the pack's own hc8 copies are (keyed by the copy itself, since no
/// bf16 matrix stands behind it) and queued onto the card from the host copy.  The key is what the reads look up.
const void* widen_place(const std::string& name, const HcFp8Copy& c, LoadPlan& reads, std::string& err) {
    const WidenedCopy* w = widen_copy(name, c, err);
    if (w == nullptr) return nullptr;
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = basalt::kernels::hc8_register(nullptr, c.rows, c.cols, &q, &s);
    if (key == nullptr) {
        err = "hc_fp8: no room for the 8-bit copy of " + name;
        return nullptr;
    }
    const uint64_t n = (uint64_t) c.rows * c.cols, sc_bytes = hc8_room(c.rows, c.cols) - n;
    int dev = 0;
    cudaGetDevice(&dev);
    for (const auto& [from, to, bytes] : {std::make_tuple((const uint8_t*) w->q.data(), (void*) q, n),
                                          std::make_tuple((const uint8_t*) w->s.data(), (void*) s, sc_bytes)}) {
        LoadItem it;   // from the table in RAM, in the start's pass
        it.from = from;
        it.bytes = bytes;
        it.dev = to;
        it.device = dev;
        reads.add(it);
    }
    return key;
}

// queue the copy's reads into `at` and register it with hc_fp8 (keyed by its codes)
void fp8_read_into(const HcFp8Copy& c, uint8_t* at, LoadPlan& reads) {
    int dev = 0;
    cudaGetDevice(&dev);
    LoadItem it;
    it.file = reads.file(c.path);
    it.off = c.codes;
    it.bytes = (uint64_t) c.rows * c.cols;
    it.dev = at;
    it.device = dev;
    reads.add(it);
    it.off = c.scales;
    it.bytes = (uint64_t) c.rows * 2;
    it.dev = at + fp8_codes_room(c);
    reads.add(it);
    basalt::kernels::hc_fp8_mix_register(at, at, (const uint16_t*) (at + fp8_codes_room(c)));
}
}  // namespace

uint64_t hc_fp8_bytes(int64_t lb, int64_t le) {
    uint64_t total = 0;
    for (const auto& [name, c] : hc_fp8_all())
        if (fp8_held(name, lb, le)) total += held_room(c);
    return total;
}

bool hc_fp8_place(WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err) {
    // widened: what the card holds is 8-bit copies, which the 8-bit machinery allocates wherever this load runs, so
    // `at` - a place in someone else's block - is not used and nothing is carved here
    const bool widen = hc_fp8_widened();
    const uint64_t bytes = hc_fp8_bytes(lb, le);
    if (!widen && at == nullptr && bytes > 0 && cudaMalloc((void**) &at, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "hc_fp8: no room for " + std::to_string(bytes >> 20) + " MiB of FP8 hyper-connection matrices";
        return false;
    }
    size_t copies = 0;
    for (const auto& [name, c] : hc_fp8_all()) {
        if (name.rfind("mtp.", 0) == 0) continue;
        const void* held = nullptr;
        if (fp8_held(name, lb, le)) {
            if (widen) {
                if ((held = widen_place(name, c, reads, err)) == nullptr) return false;
                ++copies;
            } else {
                uint8_t* codes = at;
                fp8_read_into(c, codes, reads);
                at += fp8_room(c);
                held = codes;
            }
        }
        // the row reads as a bf16 matrix whose 8-bit copy stands in for it, as a pack that ships hc8 has it
        const bool added = widen
                               ? wt.add_bf16(name, c.cols, c.rows, held)
                               : wt.add_fp8(name, c.cols, c.rows, held,
                                            held ? (const uint8_t*) held + fp8_codes_room(c) : nullptr);
        if (!added) {
            err = "hc_fp8: " + name + " is in the dense pool too";
            return false;
        }
    }
    if (copies > 0)
        basalt::log::info("basalt hc_fp8",
                          "no FP8 multiply in this build: the pack's %zu FP8 hyper-connection matrices load as 8-bit "
                          "copies (%.1f MiB of VRAM), bf16 where a read wants bf16",
                          copies, (double) bytes / 1048576.0);
    return true;
}

const uint8_t* hc_fp8_draft(const std::string& name, int rows, int cols, LoadPlan& reads) {
    const HcFp8Copy* c = hc_fp8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
    if (hc_fp8_widened()) {
        std::string err;   // the draft layer's reads take the 8-bit copy, as every other read of a widened pack does
        return (const uint8_t*) widen_place(name, *c, reads, err);
    }
    uint8_t* at = nullptr;
    if (cudaMalloc((void**) &at, fp8_room(*c)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    fp8_read_into(*c, at, reads);
    return at;
}

namespace {
/// The hyper-connection matrices, by name: (name, rows, cols).
struct Hc8Tensor { std::string name; int rows, cols; };
std::vector<Hc8Tensor> hc8_tensors(const ModelGeometry& g) {
    const int LR = (int) g.hc_lr, D = (int) (g.hc * g.n_embd), HCn = (int) g.hc;
    std::vector<Hc8Tensor> v;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        for (const char* p : {"hc_attn_", "hc_ffn_"}) {
            const std::string s(p);
            v.push_back({blk + s + "down.weight", LR, D});
            v.push_back({blk + s + "up.weight", D, LR});
            v.push_back({blk + s + "inject.weight", HCn, D});
        }
    }
    v.push_back({"output_hc_down.weight", LR, D});
    v.push_back({"output_hc_up.weight", D, LR});
    return v;
}
// the copies' size: the int8 codes and one fp16 scale per 32 values
uint64_t hc8_copy_bytes(const Hc8Tensor& t) { return (uint64_t) t.rows * (uint64_t) t.cols * 9 / 8; }
}  // namespace

uint64_t Verifier::hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g) {
    uint64_t total = 0;
    if (hc_fp8_loaded() && !hc_fp8_widened()) {   // the 2048-wide shape: the FP8 copies are the matrices' only form
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) != 0 && has(name)) total += fp8_room(c);
        return total;
    }
    // widened, the FP8 rows are read as 8-bit copies too, so they are planned here: the geometry names them and
    // hc8_copy_bytes is what hc8_register and hc8_prepare allocate
    if (!basalt::kernels::hc8_enabled()) return 0;
    for (const Hc8Tensor& t : hc8_tensors(g))
        if (has(t.name)) total += hc8_copy_bytes(t);
    return total;
}

void hc8_prepare_on_card(LoadPlan& reads, std::vector<std::tuple<const void*, int, int, std::string>> rows) {
    if (rows.empty()) return;
    reads.after_reads([rows = std::move(rows)](std::string& err) {
        for (const auto& [w, r, c, name] : rows) {
            int dev = -1;
            cudaPointerAttributes pa{};
            if (cudaPointerGetAttributes(&pa, w) == cudaSuccess && pa.type == cudaMemoryTypeDevice) dev = pa.device;
            const OnDevice on(dev);   // the matrix's own card: its reads' copies are keyed by that card's pointer
            basalt::kernels::hc8_prepare((const uint16_t*) w, r, c);
            const int8_t* q = nullptr;
            const uint16_t* sc = nullptr;
            if (!basalt::kernels::hc8_lookup(w, &q, &sc, nullptr)) {
                err = "hc8: no 8-bit copy of " + name;
                return false;
            }
        }
        return true;
    });
}

bool Verifier::prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err) {
    if ((hc_fp8_loaded() && !hc_fp8_widened()) || !basalt::kernels::hc8_enabled())
        return true;   // (hc_fp8_place placed the FP8 rows)
    const std::vector<Hc8Tensor> tensors = hc8_tensors(g);
    std::vector<std::tuple<const void*, int, int, std::string>> on_card;   // bf16 rows with no copy in the pack
    for (const Hc8Tensor& t : tensors) {
        const WeightRef* r = wt.find(t.name);
        if (r == nullptr || r->data == nullptr) continue;   // not held on this device
        const int8_t* q = nullptr;
        const uint16_t* sc = nullptr;
        if (basalt::kernels::hc8_lookup(r->data, &q, &sc, nullptr)) continue;   // widened: hc_fp8_place made its copy
        if (hc8_table_adopt(t.name, (const uint16_t*) r->data, t.rows, t.cols, reads) == nullptr) {
            if (!hc_fp8_widened()) {
                err = "hc8: no 8-bit copy of " + t.name;
                return false;
            }
            // a widened pack keeps its injections bf16: their copies are the card's own work, once the bytes have landed
            on_card.emplace_back(r->data, t.rows, t.cols, t.name);
        }
    }
    hc8_prepare_on_card(reads, std::move(on_card));
    basalt::log::info("basalt hc8", "8-bit hyper-connection copies, %.0f MiB of VRAM",
                 (double) basalt::kernels::hc8_bytes() / 1048576.0);
    return true;
}

}  // namespace basalt::core
