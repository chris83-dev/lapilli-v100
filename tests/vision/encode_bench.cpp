// Time of one image encode, step by step, as the engine's encode_image runs it (Qwen3-VL towers).
// usage: vision_encode_bench MODEL.basalt REPEATS IMAGE...   (one untimed warm-up per image, then the median)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cuda.hpp"

using namespace basalt::vision;

int main(int argc, char** argv) {
    if (argc < 4) return std::fprintf(stderr, "usage: %s MODEL.basalt REPEATS IMAGE...\n", argv[0]), 2;
    const int repeats = std::max(1, std::atoi(argv[2]));
    std::string err;
    basalt::core::ModelFile file;
    Mmproj mp;
    CudaEncoder enc;
    Geometry geo;
    geo.max_tokens = 16384;
    if (!file.open(argv[1], err) || !mp.open(file.range("vision/mmproj"), err) || !enc.init(mp, geo.max_tokens, err))
        return std::fprintf(stderr, "%s\n", err.c_str()), 1;
    std::printf("image\tsize\ttokens\tdecode\tresize\tpatchify\tencode\ttotal (ms)\n");
    for (int i = 3; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        std::vector<double> ms[5];
        Size sz;
        std::vector<float> rows, patches;
        for (int r = 0; r <= repeats; ++r) {
            auto t = std::chrono::steady_clock::now();
            const auto start = t;
            int step = 0;
            auto lap = [&] {
                const auto now = std::chrono::steady_clock::now();
                if (r) ms[step].push_back(std::chrono::duration<double, std::milli>(now - t).count());
                t = now;
                ++step;
            };
            Image img;
            if (!decode_image(bytes.data(), bytes.size(), img, err)) return std::fprintf(stderr, "%s: %s\n", argv[i], err.c_str()), 1;
            lap();
            sz = fit_size(img.w, img.h, geo);
            const Image canvas = to_canvas(img, sz);
            lap();
            patches.clear();
            patchify(canvas, geo, patches);
            lap();
            if (!enc.encode(patches, sz, rows)) return std::fprintf(stderr, "%s: %s\n", argv[i], enc.last_error().c_str()), 1;
            lap();
            if (r) ms[4].push_back(std::chrono::duration<double, std::milli>(t - start).count());
        }
        if (const char* dir = std::getenv("DUMP")) {   // the input patches and the embeddings, to compare builds
            std::string name = argv[i];
            std::replace(name.begin(), name.end(), '/', '_');
            name += "@" + std::to_string(sz.w) + "x" + std::to_string(sz.h);
            auto put = [&](const char* ext, const std::vector<float>& v) {
                std::ofstream(std::string(dir) + "/" + name + ext, std::ios::binary)
                    .write((const char*) v.data(), (std::streamsize) (v.size() * sizeof(float)));
            };
            put(".f32", rows);
            put(".patches", patches);
        }
        std::printf("%s\t%dx%d\t%d", argv[i], sz.w, sz.h, sz.w / 32 * (sz.h / 32));
        for (auto& v : ms) {
            std::sort(v.begin(), v.end());
            std::printf("\t%.0f", v[v.size() / 2]);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
}
