// tests/models/qwen4exp/dm_sync_mirror_test.cpp - Verifier::dm_sync invalidates a shadow when one of its
// peer-side uploads fails: the shadow had just advanced over the changed span, so without mirror_unknown
// the next sync sees no change and never retries a half-written table.  Each copy site is forced to fail
// in turn (a bad destination) and the shadow must come out all kMirrorUnknown.  Host-driven, no model;
// exit 77 without a GPU.  The two table_put branches are not exercised: see the note in main.
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/verify_types.hpp"
#include "basalt/core/peer_experts.hpp"
#include "models/qwen4exp/decode/verify/expert_plan.hpp"
#include "models/qwen4exp/decode/verify/table_puts.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {
struct DmSyncTestAccess {   // (the name Verifier and PeerExperts befriend)
    static void setup(Verifier& v, DecMoe& dm, const VerifyHits& hits, PeerExperts& peer, cudaStream_t stream) {
        v.dm_ = &dm;
        v.hits_ = hits;
        v.cs_ = stream;
        v.device_ = 0;
        v.peer_ = &peer;
    }
    static void residency(PeerExperts& p, const std::vector<int32_t>& res) { p.res_ = res; }
    static bool dm_sync(Verifier& v, std::string& err) { return v.dm_sync(err); }
};
}  // namespace basalt::core

namespace {

using basalt::core::DecMoe;
using basalt::core::DmSyncTestAccess;
using basalt::core::PeerExperts;
using basalt::core::Verifier;
using basalt::core::VerifyHits;
using basalt::core::verify_detail::kMirrorUnknown;

int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("dm_sync_mirror_test: FAIL %s\n", what);
    ++fails;
}

bool all_unknown(const std::vector<int32_t>& sh) {
    return std::all_of(sh.begin(), sh.end(), [](int32_t v) { return v == kMirrorUnknown; });
}

// A table of LE slots: -1 (absent) or a small slot id, so a change is a slot appearing or leaving.
std::vector<int32_t> start_table(size_t le) {
    std::vector<int32_t> t(le);
    for (size_t i = 0; i < le; ++i) t[i] = i % 3 == 0 ? (int32_t) (i / 3) : -1;
    return t;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    constexpr size_t LE = 2048;   // past kDmTablePutMax * 4 (1280): the wholesale-copy branch is reachable
    cudaStream_t stream = nullptr, peer_stream = nullptr, x_stream = nullptr;
    int32_t* d_res1 = nullptr, * d_xres = nullptr;
    unsigned long long* d_ptab = nullptr, * d_xptab = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess || cudaStreamCreate(&peer_stream) != cudaSuccess ||
        cudaStreamCreate(&x_stream) != cudaSuccess || cudaMalloc(&d_res1, LE * 4) != cudaSuccess ||
        cudaMalloc(&d_ptab, LE * 8) != cudaSuccess || cudaMalloc(&d_xres, LE * 4) != cudaSuccess ||
        cudaMalloc(&d_xptab, LE * 8) != cudaSuccess)
        return 77;
    // The two table_put failure branches (a launch on a bad stream) are not exercised here: this driver's
    // cuLaunchKernel segfaults on an invalid stream handle instead of returning an error, so no bad stream
    // fails a put cleanly.  The four copy branches below fail the same way and take the same one line.

    {   // the Verifier owns dm and its peer buffers/streams (dm_free at destruction): everything it touches
        // dies with it, so the main stream outlives the scope
        Verifier v;
        DecMoe* dm = new DecMoe();
        PeerExperts peer, xpeer;
        const std::vector<int32_t> h_res = start_table(LE);   // shadow0's table: never moves, so its section is skipped
        VerifyHits hits;
        hits.h_res = h_res.data();
        hits.blob = 4096;
        dm->shadow0 = h_res;
        dm->pdev = 0;
        dm->ps = peer_stream;
        dm->shadow1 = start_table(LE);
        DmSyncTestAccess::setup(v, *dm, hits, peer, stream);
        DmSyncTestAccess::residency(peer, dm->shadow1);

        DecMoe::XPeer& x = dm->xp.emplace_back();
        x.peer = &xpeer;
        x.dev = 0;
        x.ps = x_stream;
        x.shadow = start_table(LE);
        DmSyncTestAccess::residency(xpeer, x.shadow);

        std::string err;
        auto sync = [&] { err.clear(); (void) cudaGetLastError(); return DmSyncTestAccess::dm_sync(v, err); };
        // back to the baseline on both sides: a failed site left the shadow all unknown, and the next site's
        // small change must stay small
        auto reset1 = [&] {
            dm->shadow1 = start_table(LE);
            DmSyncTestAccess::residency(peer, dm->shadow1);
        };
        auto resetx = [&] {
            x.shadow = start_table(LE);
            DmSyncTestAccess::residency(xpeer, x.shadow);
        };

    // --- the first peer ---
    {   // 1. copy_small into res1 fails
        auto now = dm->shadow1;
        now[5] = 4242;
        DmSyncTestAccess::residency(peer, now);
        dm->res1 = (int32_t*) 0x1;
        dm->ptab = d_ptab;
        check(!sync(), "site 1 (res1 copy) reported a failure");
        check(all_unknown(dm->shadow1), "site 1 (res1 copy) left shadow1 known");
        dm->res1 = d_res1;
        reset1();
    }
    {   // 2. the wholesale ptab copy fails (every entry changed)
        std::vector<int32_t> now(LE);
        for (size_t i = 0; i < LE; ++i) now[i] = 1000 + (int32_t) i;
        DmSyncTestAccess::residency(peer, now);
        dm->ptab = (unsigned long long*) 0x1;
        check(!sync(), "site 2 (ptab wholesale) reported a failure");
        check(all_unknown(dm->shadow1), "site 2 (ptab wholesale) left shadow1 known");
        dm->ptab = d_ptab;
        reset1();
    }
    {   // the first peer's good path: a small change publishes and the shadow takes it
        auto now = dm->shadow1;
        now[11] = 111;
        DmSyncTestAccess::residency(peer, now);
        check(sync(), "the first peer's good path syncs");
        check(dm->shadow1 == now, "the first peer's good path takes the shadow");
        cudaDeviceSynchronize();
        (void) cudaGetLastError();
        reset1();
    }

    // --- a further peer ---
    {   // 4. copy_small into x.res fails
        auto now = x.shadow;
        now[5] = 4242;
        DmSyncTestAccess::residency(xpeer, now);
        x.res = (int32_t*) 0x1;
        x.ptab = d_xptab;
        check(!sync(), "site 4 (x.res copy) reported a failure");
        check(all_unknown(x.shadow), "site 4 (x.res copy) left x.shadow known");
        x.res = d_xres;
        resetx();
    }
    {   // 5. the wholesale x.ptab copy fails (every entry changed)
        std::vector<int32_t> now(LE);
        for (size_t i = 0; i < LE; ++i) now[i] = 1000 + (int32_t) i;
        DmSyncTestAccess::residency(xpeer, now);
        x.ptab = (unsigned long long*) 0x1;
        check(!sync(), "site 5 (x.ptab wholesale) reported a failure");
        check(all_unknown(x.shadow), "site 5 (x.ptab wholesale) left x.shadow known");
        x.ptab = d_xptab;
        resetx();
    }
    {   // the further peer's good path
        auto now = x.shadow;
        now[11] = 111;
        DmSyncTestAccess::residency(xpeer, now);
        check(sync(), "the further peer's good path syncs");
        check(x.shadow == now, "the further peer's good path takes the shadow");
        cudaDeviceSynchronize();
        (void) cudaGetLastError();
    }
    }   // the Verifier (and dm_free) release their streams and buffers here, cs_ included
    if (fails == 0) std::printf("dm_sync_mirror_test: ok\n");
    return fails ? 1 : 0;
}
