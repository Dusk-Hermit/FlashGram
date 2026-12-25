#pragma once
#include <cstdint>

// Independent administration diagnosis only. Never a native normal-IO fallback.
struct EngramAdminDirection {
 uint32_t mode,cid;
 uint64_t asq,acq,destination;
 uint32_t aqa,cc,csts;
 uint32_t command[16],sq_cuda[16],sq_bar[16],completion[4];
 uint32_t reference[16],actual[16],bar_actual[16];
 int host_reference_rc,completion_seen,status,cid_matches,sqid_matches,sqhead_matches;
 int sq_bar_rc,data_bar_rc;
 uint32_t sq_cuda_mismatches,sq_bar_mismatches,data_mismatches,bar_mismatches;
 uint32_t quiesced_before_observation;
};

inline bool engram_admin_direction_pass(const EngramAdminDirection& row) {
 return row.host_reference_rc==0 && row.completion_seen==1 && row.status==0 &&
        row.cid_matches==1 && row.sqid_matches==1 && row.sqhead_matches==1 &&
        row.data_mismatches==0 && row.quiesced_before_observation==1 &&
        (row.mode!=2 || (row.sq_bar_rc==0 && row.sq_cuda_mismatches==0 && row.sq_bar_mismatches==0)) &&
        (row.mode!=3 || (row.data_bar_rc==0 && row.bar_mismatches==0));
}
