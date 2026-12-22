#pragma once
// The coded form under a shard table (uneven or empty shards, r4d_ar_shards.h). _coded_w_bytes is
// the slot a message of at most n_elem needs, _coded_w_ok whether one message and slot fit.
long long r4d_ar_twoshot_4rank_coded_w_bytes(long long n_elem, const int* shard_weights);
int r4d_ar_twoshot_4rank_coded_w_ok(long long n_elem, long long dtype, long long slot_stride16,
                                    const int* shard_weights);
void r4d_ar_twoshot_4rank_exact_coded_w(long long peer_scratch0, long long peer_scratch1, long long peer_scratch2,
                                        long long peer_flags0, long long peer_flags1, long long peer_flags2,
                                        long long my_scratch, long long my_flags, long long seq_ctrs,
                                        long long slot_stride16, long long inp, long long out, long long n_elem,
                                        long long rank, long long stream, long long nblocks, long long nthreads,
                                        long long drain, long long acq, long long pub, long long gate, long long gate_ctr,
                                        long long chain, const int* shard_weights);
