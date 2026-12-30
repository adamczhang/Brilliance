/* replica.h -- a generator's staged pass, carried to a rank in another process.
 *
 * Brilliance. In one process a driver (pass.h) stages a pass once in pinned host memory, copies it
 * to every rank's card and hands each rank a RadBatch whose pointers name that rank's copy. In a
 * process-per-card job the driver runs in the leader alone, on its own card. What it staged crosses
 * whole: the used bytes of its staging (the rows section, ppc/rows.h), then one GENPASS section with
 * the RadBatch, the generator's own batch, the KV groups' views and the host arrays the plugin reads.
 * A follower holds this replica, a slab of the leader's size on its card and one in pinned memory,
 * and runs the pass from it. It knows nothing of the request, the schedule or the kind of generator.
 *
 * No address crosses. pass_record writes each pointer as a place (which area, how far in), and the
 * follower makes its own address of it. A pointer that is in no area the driver stated fails the
 * pass on the leader, by the field's name, before anything is sent.
 *
 * The fields that hold pointers are listed here, struct by struct. tests/gen_replica_test.cpp reads
 * abi/rad_runtime.h and fails when a pointer there is missing from the lists. */
#pragma once
#include "gen/pass.h"
#include "ppc/wire.h"
#include "rad_core.h"      /* VideoGenPass */
#include "rad_runtime.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {
namespace gen {

/* Every pointer of a batch but those to the other structs (kv and the generator batches), which the
 * record carries whole. `f(field, name)` may change the field. */
template <class F> void each_pointer(RadBatch& b, F&& f) {
#define P(x) f(b.x, #x)
    P(token_ids); P(positions); P(cu_seqlens); P(seq_ids); P(lora_slot); P(out_ids); P(q_lens);
    P(ctx_lens); P(num_accepted); P(spec_parent); P(checkpoint_tok); P(checkpoint_slot);
    P(draft_out_ids); P(rope_pos); P(mm_rows); P(mm_embd); P(enc_pixels); P(enc_coord); P(enc_cu);
    P(enc_seg_h); P(enc_seg_w); P(plugin_words); P(plugin_cu); P(plugin_words_h); P(plugin_cu_h);
    P(kv_used_max_h); P(positions_h); P(bidi_row); P(bidi_n); P(bidi_seq); P(bidi_used);
    P(anchor_rows); P(ckpt_cu); P(vl_mask); P(prefill_tail_h); P(mm_cu);
    for (auto& p : b.mm_aux) f(p, "mm_aux");
}
template <class F> void each_pointer(RadKVGroupBatch& b, F&& f) {
    P(slot_mapping); P(block_table); P(seqused); P(state_index); P(seqused_h);
}
template <class F> void each_pointer(RadGenBatch& b, F&& f) {
    P(src); P(rope); P(seg); P(seg_h); P(seg_bidi_h); P(seg_cu); P(seg_start); P(slot_mapping);
    P(px); P(px_h); P(px_cu); P(inp_mask); P(lane_h); P(sigma); P(sigma_next); P(cfg); P(pair);
    P(lane); P(lane_dh); P(flags); P(seed); P(valid_cu); P(img_cu); P(img_rows); P(mode_cu);
    P(rope_f); P(mode_rows); P(mode_src); P(mode_ccu); P(n_mode_h); P(mode_rope_f); P(aux_ids);
    P(aux_cu); P(sigma_prev); P(timestep); P(sampler); P(step); P(size_px); P(entry_h); P(tokens_h);
    P(ref_log_bias); P(mode_sigma); P(sigma_prev2);
}
template <class F> void each_pointer(RadAudioGenBatch& b, F&& f) {
    P(lane); P(lane_h); P(last); P(last_h); P(frame); P(frame_h); P(seed); P(slot); P(last_row);
    P(prefix); P(t); P(t_next); P(cfg); P(pair); P(win_lane); P(win_lane_h); P(flags); P(flags_h);
    P(win_index); P(win_index_h); P(win_frame0); P(win_frame0_h); P(win_frames); P(win_frames_h);
    P(lat_cu); P(lat_cu_h); P(lat_src); P(prev_slot); P(prev_pos); P(prev_used); P(ref_audio);
    P(ref_cu); P(ref_cu_h); P(ref_frame); P(ref_frame_h); P(prompt_cu_h); P(ref_len_h);
}
template <class F> void each_pointer(RadVideoGenBatch& b, F&& f) {
    P(geom_d); P(lane_d); P(first_d); P(seg_cu); P(lat_cu); P(t_video); P(t_audio); P(sched);
    P(pos); P(seed); P(upscale); P(guidance_h); P(image); P(guidance); P(enc_pixels);
    P(enc_samples); P(enc_geom_d); P(ref_tab); P(mod_cu); P(step_seed); P(er_sde);
}
template <class F> void each_pointer(RadVideoGenCont& b, F&& f) {
    P(cont_weights);
}
/* What stands behind RadBatch::vgen_b: a plugin asks for the second part by rad_video_gen_cont. */
template <class F> void each_pointer(VideoGenPass& b, F&& f) {
    each_pointer(b.v, f);
    each_pointer(b.cont, f);
}
template <class F> void each_pointer(RadShapeGenBatch& b, F&& f) {
    P(patches); P(sigma); P(sigma_next); P(cfg); P(pair); P(lanes); P(flags); P(seed); P(lat_cu);
    P(query); P(query_cu);
}
template <class F> void each_pointer(RadFilterBatch& b, F&& f) {
    P(pixels);
#undef P
}

/* The GENPASS section of rank 0's staged pass `b`. RAD_E_UNSUPPORTED with `why` naming the field for
 * a pointer outside what the driver stated. */
int pass_record(const RadBatch& b, const IPassDriver::Staged& s, int32_t lora_slot,
                std::vector<uint8_t>* out, std::string* why);

class Replica {
public:
    ~Replica() { fini(); }
    /* `bytes` is the leader's slab. The stream is the rank's, which its passes run on. */
    int  init(int64_t bytes, int device, RadStream stream);
    void fini();

    /* The pinned slab the pass's bytes land in. */
    char*   host() const { return host_; }
    int64_t bytes() const { return bytes_; }
    /* Upload the used regions behind what the stream holds, and point this rank's batch at them.
     * Null, with `why`, for a record that does not fit this rank. */
    const RadBatch* apply(const uint8_t* rec, int64_t n, std::string* why);
    int32_t lora_slot() const { return lora_slot_; }
    /* The pass has run: the next one may be staged. Its bytes are read by the copies until then. */
    int  done();

private:
    int       device_ = 0;
    RadStream stream_ = nullptr;
    char*     host_ = nullptr;
    char*     dev_ = nullptr;
    int64_t   bytes_ = 0;
    int32_t   lora_slot_ = -1;
    RadBatch                     batch_{};
    std::vector<uint64_t>        own_;      /* the generator's own batch */
    std::vector<RadKVGroupBatch> kv_;
    std::vector<uint64_t>        arrays_;
};

}  /* namespace gen */
}  /* namespace rad */
