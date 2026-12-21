// Standalone teacher forcing through the public llama API.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Tokens = std::vector<llama_token>;

static Tokens tokenize(const llama_vocab * vocab, const std::string & text) {
    Tokens ids(text.size() + 8);
    int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), false, true);
    if (n <= 0) throw std::runtime_error("tokenization failed");
    ids.resize(n);
    return ids;
}

static void decode(llama_context * ctx, const Tokens & ids, int start, int n) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("batch allocation failed");
    for (int i = 0; i < n; ++i) {
        llama_pos pos = start + i;
        if (llama_batch_ext_add_token(batch.get(), 0, ids[pos]) != i ||
            !llama_batch_ext_set_pos(batch.get(), i, &pos))
            throw std::runtime_error("invalid token position");
    }
    if (!llama_batch_ext_set_output_logits(batch.get(), n - 1, true) ||
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
        throw std::runtime_error("decode failed");
}

int main(int argc, char ** argv) try {
    if (argc != 5) throw std::runtime_error("expected model, mode, prompt, answer");
    std::string mode(argv[2]), text(argv[3]), answer(argv[4]);
    if ((mode != "f16" && mode != "q8_0") || text.empty() || answer.empty())
        throw std::runtime_error("invalid arguments");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("model load failed");
    auto vocab = llama_model_get_vocab(model.get());
    auto prompt = tokenize(vocab, text);
    auto full = tokenize(vocab, text + answer);
    if (full.size() <= prompt.size() || full.size() > 8192 ||
        !std::equal(prompt.begin(), prompt.end(), full.begin()))
        throw std::runtime_error("unsafe continuation boundary or length");

    auto cp = llama_context_default_params();
    cp.n_ctx = 8192;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    cp.type_k = mode == "f16" ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_F16;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("context creation failed");
    for (size_t i = 0; i < prompt.size(); i += 128)
        decode(ctx.get(), prompt, i, std::min<size_t>(128, prompt.size() - i));

    const int n = llama_vocab_n_tokens(vocab);
    std::cout << std::setprecision(17) << n << '\n';
    for (auto id : prompt) std::cout << id << ' ';
    std::cout << '\n';
    for (size_t i = prompt.size(); i < full.size(); ++i) {
        if (i > prompt.size()) decode(ctx.get(), full, i - 1, 1);
        auto logits = llama_get_logits_ith(ctx.get(), -1);
        if (!logits || full[i] < 0 || full[i] >= n) throw std::runtime_error("invalid logits");
        const double peak = *std::max_element(logits, logits + n);
        double mass = 0;
        for (int j = 0; j < n; ++j) mass += std::exp(logits[j] - peak);
        if (!std::isfinite(mass) || mass < 1) throw std::runtime_error("invalid softmax");
        std::cout << full[i] << ' ' << logits[full[i]] << ' ' << peak << ' ' << mass << '\n';
    }
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
