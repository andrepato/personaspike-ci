// PersonaSpike wrapper over stable-diffusion.cpp's public C API.
// See include/sd_wrapper.h. API usage follows upstream
// docs/guides/c_api.md exactly (opaque option objects + setters,
// sd_ctx_create, sd_generate_image, sd_result_* accessors).

#include "sd_wrapper.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "stable-diffusion.h"

namespace {

// The upstream progress/preview callbacks are process-global, and the
// Swift side serialises generation — so the active call's callbacks
// live here.
sdw_progress_fn g_progress = nullptr;
sdw_preview_fn g_preview = nullptr;
sdw_log_fn g_log = nullptr;
void * g_user = nullptr;
sd_ctx_t * g_ctx = nullptr;

// Build 7: wrapper + engine log lines flow to the Swift run log. The
// engine's own log stream (component loads, residency plan, VAE
// decode) is the sub-stage breadcrumb source for the image stage's
// measured peak; the wrapper's SDW lines state the exact option set
// requested and the backend that actually initialised.
void wlog(const std::string & line) {
    if (g_log) g_log(line.c_str(), g_user);
}

void on_sd_log(sd_log_level_t level, const char * text, void * /*data*/) {
    if (!g_log || !text) return;
    const char * tag = level == SD_LOG_ERROR   ? "ERR"
                       : level == SD_LOG_WARN  ? "WRN"
                       : level == SD_LOG_INFO  ? "INF"
                       : level == SD_LOG_DEBUG ? "DBG"
                                               : "VRB";
    std::string line(text);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (line.size() > 300) line.resize(300);
    wlog(std::string("SD ") + tag + " " + line);
}
// Build 6: g_ctx is read by sdw_cancel (any thread — Stop button,
// BG expiration) while the generate thread creates and frees it.
// Builds ≤5 raced: cleanup freed the context and only then nulled
// g_ctx, so a cancel landing in that window called
// sd_cancel_generation on freed memory. All g_ctx access now goes
// through this mutex, and cleanup nulls BEFORE freeing.
std::mutex g_ctx_mutex;
std::atomic<bool> g_cancelled{false};

void on_progress(int step, int steps, float /*time*/, void * /*data*/) {
    if (g_progress) g_progress(step, steps, g_user);
}

// sd tensors: U8 image, dims listed [C, W, H] with dim 0 the most
// contiguous — i.e. packed per-pixel channel-interleaved storage.
// Convert defensively: find which dim is 3 (channels).
bool tensor_to_rgb(const sd_tensor_t * tensor, uint8_t ** out_rgb, int * out_w, int * out_h) {
    if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8 || sd_tensor_rank(tensor) != 3) return false;
    const int64_t d0 = sd_tensor_dim(tensor, 0);
    const int64_t d1 = sd_tensor_dim(tensor, 1);
    const int64_t d2 = sd_tensor_dim(tensor, 2);
    const uint8_t * data = static_cast<const uint8_t *>(sd_tensor_data(tensor));
    if (!data) return false;

    int w = 0, h = 0;
    // Layout A (documented): dims [C=3, W, H], channel fastest.
    // Layout B: dims [W, H, C=3], channel slowest-plane — handled by
    // de-planarising. Layout C: dims [H, W, C] channel fastest per row.
    uint8_t * rgb = nullptr;
    if (d0 == 3) {
        w = static_cast<int>(d1);
        h = static_cast<int>(d2);
        rgb = static_cast<uint8_t *>(malloc(static_cast<size_t>(w) * h * 3));
        if (!rgb) return false;
        memcpy(rgb, data, static_cast<size_t>(w) * h * 3);
    } else if (d2 == 3) {
        // Could be [W, H, 3] planar (channel planes of W*H) — the sd
        // convention "contiguous dimension first" makes dim0 fastest,
        // so [W, H, C] means W fastest, then H, then C: NOT planar;
        // pixel (x, y) channel c sits at ((c * d1) + y) * d0 + x.
        w = static_cast<int>(d0);
        h = static_cast<int>(d1);
        rgb = static_cast<uint8_t *>(malloc(static_cast<size_t>(w) * h * 3));
        if (!rgb) return false;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                for (int c = 0; c < 3; c++) {
                    rgb[(static_cast<size_t>(y) * w + x) * 3 + c] =
                        data[(static_cast<size_t>(c) * h + y) * w + x];
                }
            }
        }
    } else {
        return false;
    }
    *out_rgb = rgb;
    *out_w = w;
    *out_h = h;
    return true;
}

void on_preview(int step, int /*frame_count*/, const sd_tensor_t * const * frames, bool /*is_noisy*/, void * /*data*/) {
    if (!g_preview || !frames || !frames[0]) return;
    uint8_t * rgb = nullptr;
    int w = 0, h = 0;
    if (tensor_to_rgb(frames[0], &rgb, &w, &h)) {
        g_preview(rgb, w, h, step, g_user);
        free(rgb);
    }
}

void set_error(char * err_buf, int err_buf_len, const std::string & fallback) {
    if (!err_buf || err_buf_len <= 0) return;
    const char * last = sd_get_last_error();
    const std::string message = (last && last[0]) ? std::string(last) : fallback;
    snprintf(err_buf, static_cast<size_t>(err_buf_len), "%s", message.c_str());
}

}  // namespace

int sdw_generate(const sdw_params_t * params,
                 sdw_progress_fn progress,
                 sdw_preview_fn preview,
                 void * user_data,
                 uint8_t ** out_rgb, int * out_width, int * out_height,
                 char * err_buf, int err_buf_len) {
    if (!params || !params->model_path || !params->prompt || !out_rgb || !out_width || !out_height) {
        if (err_buf && err_buf_len > 0) snprintf(err_buf, static_cast<size_t>(err_buf_len), "invalid arguments");
        return -1;
    }
    *out_rgb = nullptr;
    *out_width = 0;
    *out_height = 0;
    g_progress = progress;
    g_preview = preview;
    g_log = params->log;
    g_user = user_data;
    g_cancelled = false;

    // Engine logs from here on land in the run log (component load
    // order, residency plan, decode) — installed before ctx creation
    // so the load itself is covered.
    sd_set_log_callback(on_sd_log, nullptr);
    sd_set_progress_callback(on_progress, nullptr);
    if (preview) {
        // VAE-decoded preview every step: the PiP window shows the
        // actual emerging image, not a latent projection.
        sd_set_preview_callback(on_preview, "vae", 1, true, false, nullptr);
    } else {
        sd_set_preview_callback(nullptr, "none", 0, false, false, nullptr);
    }

    sd_img_gen_opt_t * img_opt = sd_img_gen_opt_create();
    sd_ctx_t * ctx = nullptr;
    sd_result_t * result = nullptr;
    int rc = 1;

    // Build 7: context options are built by this lambda so a failed
    // Metal context can be retried once with backend "cpu" (the
    // runtime backend switch: Metal preferred, CPU fallback, both
    // logged). Option names are the ones registered in the vendored
    // sd/api/options.cpp; a rejected option is logged, never silent.
    auto build_ctx_opt = [&](const char * backend) -> sd_ctx_opt_t * {
        sd_ctx_opt_t * opt = sd_ctx_opt_create();
        if (!opt) return nullptr;
        if (sd_opt_set_string(opt, "model_path", params->model_path) != SD_STATUS_OK) {
            sd_opt_free(opt);
            return nullptr;
        }
        if (params->vae_path && params->vae_path[0]) {
            if (sd_opt_set_string(opt, "vae_path", params->vae_path) != SD_STATUS_OK) {
                sd_opt_free(opt);
                return nullptr;
            }
        }
        if (params->n_threads > 0) sd_opt_set_int(opt, "n_threads", params->n_threads);
        sd_opt_set_bool(opt, "enable_mmap", true);
        if (backend && backend[0]) {
            if (sd_opt_set_string(opt, "backend", backend) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED backend");
        }
        if (params->wtype && params->wtype[0]) {
            if (sd_opt_set_string(opt, "wtype", params->wtype) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED wtype");
        }
        if (params->tensor_type_rules && params->tensor_type_rules[0]) {
            if (sd_opt_set_string(opt, "tensor_type_rules", params->tensor_type_rules) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED tensor_type_rules");
        }
        if (params->flash_attn) {
            // diffusion_flash_attn drives the sampler's attention
            // (flash_attn_mode=on for the diffusion module — the
            // score matrix is never materialised).
            //
            // Build 10: the generic "flash_attn" option is NO LONGER
            // set. It forced flash_attn_mode=on for EVERY module,
            // including the CLIP text encoder and the VAE, bypassing
            // the engine's per-backend probe (ModelRuntime::
            // flash_attention_for: Auto probes ggml_backend_
            // supports_op, On trusts it blindly). On device (Build 9,
            // iPhone 13, compact tier) the positive prompt encode —
            // the first CLIP compute of the run — returned an empty
            // condition and generation failed with "prompt encoding
            // failed" before sampling, while the identical engine
            // and options encode fine standalone on the host. CLIP
            // attends over 77 tokens, so flash attention buys it
            // nothing; leaving the option unset restores the
            // engine's probed Auto mode for CLIP/VAE (upstream
            // sd.cpp behaviour) and keeps the forced mode only
            // where the memory win lives: the UNet.
            if (sd_opt_set_bool(opt, "diffusion_flash_attn", true) != SD_STATUS_OK)
                wlog("SDW OPT REJECTED diffusion_flash_attn");
        }
        return opt;
    };

    const std::string requested_backend = params->backend ? params->backend : "";
    wlog(std::string("SDW CONFIG backend=") + (requested_backend.empty() ? "default" : requested_backend) +
         " wtype=" + (params->wtype ? params->wtype : "keep") +
         " rules=" + (params->tensor_type_rules ? params->tensor_type_rules : "none") +
         " flash_attn=" + (params->flash_attn ? "on" : "off") +
         " vae_tile=" + std::to_string(params->vae_tile_size) +
         " auto_fit=default(on) mmap=on");

    sd_ctx_opt_t * ctx_opt = build_ctx_opt(params->backend);
    if (!ctx_opt || !img_opt) {
        set_error(err_buf, err_buf_len, "out of memory creating options");
        goto cleanup;
    }

    if (sd_ctx_create(ctx_opt, &ctx) != SD_STATUS_OK || !ctx) {
        if (requested_backend.find("metal") != std::string::npos) {
            // Runtime fallback: log it and retry once on CPU with
            // the same weights/precision options.
            wlog("SDW BACKEND FALLBACK metal->cpu (sd_ctx_create failed)");
            sd_opt_free(ctx_opt);
            ctx_opt = build_ctx_opt("cpu");
            if (!ctx_opt || sd_ctx_create(ctx_opt, &ctx) != SD_STATUS_OK || !ctx) {
                set_error(err_buf, err_buf_len, "sd_ctx_create failed (metal and cpu)");
                goto cleanup;
            }
            wlog("SDW CTX OK backend=cpu (fallback)");
        } else {
            set_error(err_buf, err_buf_len, "sd_ctx_create failed");
            goto cleanup;
        }
    } else {
        wlog(std::string("SDW CTX OK backend=") + (requested_backend.empty() ? "default" : requested_backend));
    }
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        g_ctx = ctx;
    }

    if (sd_opt_set_string(img_opt, "prompt", params->prompt) != SD_STATUS_OK ||
        sd_opt_set_string(img_opt, "negative_prompt", params->negative_prompt ? params->negative_prompt : "") != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "width", params->width) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "height", params->height) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "seed", params->seed) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "batch_count", 1) != SD_STATUS_OK ||
        sd_opt_set_int(img_opt, "sample.steps", params->steps) != SD_STATUS_OK ||
        sd_opt_set_string(img_opt, "sample.method", "euler_a") != SD_STATUS_OK ||
        sd_opt_set_float(img_opt, "sample.guidance.txt_cfg", params->cfg_scale) != SD_STATUS_OK) {
        set_error(err_buf, err_buf_len, "generation options rejected");
        goto cleanup;
    }

    // Build 7: tiled VAE decode. Tile sizes are in OUTPUT pixels
    // (the engine divides by the VAE scale factor); 256 px tiles on
    // the compact tier cut the decode working set ~9x at 512x768.
    // target_overlap keeps the engine default (0.5).
    if (params->vae_tile_size > 0) {
        if (sd_opt_set_bool(img_opt, "vae_tiling.enabled", true) != SD_STATUS_OK ||
            sd_opt_set_int(img_opt, "vae_tiling.tile_size_w", params->vae_tile_size) != SD_STATUS_OK ||
            sd_opt_set_int(img_opt, "vae_tiling.tile_size_h", params->vae_tile_size) != SD_STATUS_OK) {
            wlog("SDW OPT REJECTED vae_tiling");
        } else {
            wlog(std::string("SDW VAE TILING on tile=") + std::to_string(params->vae_tile_size) + "px");
        }
    }

    // Build 9: apply the LoRA (if any) on the image options. The
    // engine merges it into the model weights at generation time
    // (lora_apply_mode on the context defaults to applying at load).
    // A rejected LoRA option is fatal to the call, not silent: the
    // A/B proof depends on the LoRA actually being applied.
    if (params->lora_path && params->lora_path[0]) {
        sd_lora_t lora;
        lora.is_high_noise = false;
        lora.multiplier = params->lora_multiplier;
        lora.path = params->lora_path;
        if (sd_opt_set_loras(img_opt, "loras", &lora, 1) != SD_STATUS_OK) {
            set_error(err_buf, err_buf_len, "loras option rejected");
            goto cleanup;
        }
        wlog(std::string("SDW LORA path=") + params->lora_path +
             " multiplier=" + std::to_string(params->lora_multiplier));
    }

    if (sd_generate_image(ctx, img_opt, &result) != SD_STATUS_OK || !result) {
        if (g_cancelled.load()) {
            if (err_buf && err_buf_len > 0) snprintf(err_buf, static_cast<size_t>(err_buf_len), "cancelled");
            rc = -18;
        } else {
            set_error(err_buf, err_buf_len, "sd_generate_image failed");
        }
        goto cleanup;
    }
    if (sd_result_get_image_count(result) < 1) {
        set_error(err_buf, err_buf_len, "generation produced no image");
        goto cleanup;
    }
    if (!tensor_to_rgb(sd_result_get_image(result, 0), out_rgb, out_width, out_height)) {
        set_error(err_buf, err_buf_len, "result image tensor has an unexpected layout");
        goto cleanup;
    }
    rc = 0;

cleanup:
    if (result) sd_result_free(result);
    if (ctx) {
        // Null BEFORE free, under the mutex (build 6): a concurrent
        // sdw_cancel either sees the live context (and cancels a
        // generation that is ending anyway) or sees nullptr — never
        // a dangling pointer.
        {
            std::lock_guard<std::mutex> lock(g_ctx_mutex);
            if (g_ctx == ctx) g_ctx = nullptr;
        }
        sd_ctx_free(ctx);
    }
    if (ctx_opt) sd_opt_free(ctx_opt);
    if (img_opt) sd_opt_free(img_opt);
    sd_set_progress_callback(nullptr, nullptr);
    sd_set_preview_callback(nullptr, "none", 0, false, false, nullptr);
    sd_set_log_callback(nullptr, nullptr);
    g_progress = nullptr;
    g_preview = nullptr;
    g_log = nullptr;
    g_user = nullptr;
    return rc;
}

void sdw_free_image(uint8_t * rgb) { free(rgb); }

void sdw_cancel(void) {
    g_cancelled = true;
    sd_ctx_t * ctx = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ctx_mutex);
        ctx = g_ctx;
    }
    if (ctx) sd_cancel_generation(ctx, SD_CANCEL_ALL);
}

const char * sdw_version(void) {
    return "stable-diffusion.cpp master 52491bd (vendored, CPU+Metal backends, embedded metallib, build 7 opts + build 9 loras)";
}
