#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {
void steer_init_fold(int n, const int* asymId, const int* isLigand, const int* residueIndex,
                     uint64_t seed, cudaStream_t stream);
void steer_set_recycle(int passIdx, int totalPasses, uint64_t seed, cudaStream_t stream);
void steer_set_batch_seed(uint64_t seed);
void steer_finish_fold(cudaStream_t stream);

int steer_sp_rand_seed(void);
int steer_sp_audit_enabled(void);
int steer_trunk_enabled(void);
int steer_diff_enabled(void);
void steer_set_trunk_suppress(int on);
void steer_set_diff_suppress(int on);
int steer_diff_anneal_step(void);
int steer_wants_per_seed_batch(void);

void steer_randomize_sp_masks(uint32_t* spBuf, int n, int heads, int itemKind,
                              int spDiag, uint32_t shKey, uint32_t shAll,
                              int spSlot, cudaStream_t stream);

void steer_audit_sp_mass(const void* qPtr, const void* kPtr,
                         const half* rawBias, int biasD0, int biasD1, bool biasT,
                         int qLayout, int kStrideInfo, const uint32_t* spBuf,
                         int n, int heads, float scale, bool is8, bool isReuse,
                         cudaStream_t stream);

void steer_trunk_triattn_bias(half* bias, int heads, int n, int stride, bool biasIsTrans,
                              const char* pre, bool tr, cudaStream_t stream);

void steer_prepare_diffusion_bias(half* const* biasHalf, int nblocks, int heads, int n,
                                  int stride, cudaStream_t stream);

void steer_restore_clean_diffusion_bias(half* const* biasHalf, int nblocks, int heads, int n,
                                        int stride, cudaStream_t stream);
void steer_blend_clean_diffusion_bias(half* const* biasHalf, int nblocks, int heads, int n,
                                      int stride, float alphaClean, cudaStream_t stream);

// v2-Final: Hard C365-C368 anti-compound veto & cross-model auto-presets (no-op when steering OFF)
void steer_apply_env_veto(void);
void steer_apply_model_preset(const char* family, int recycles);

// Wave 1 Next-Gen Steering Hooks (all default OFF -> 100% bit-exact parity)
float steer_sdedit_sigma(void);
int steer_sdedit_stop(void);

int steer_chiral_enabled(void);
void steer_init_chiral(int tokens, int dense, const float* refPos, const float* refMask,
                       const int* refElement, const int* refSpaceUid, const int* isLigand,
                       cudaStream_t stream);
void steer_apply_chiral_proj(const float* dIn, float* dOut, float tHat, size_t atoms, int ns,
                             cudaStream_t stream);

int steer_atom_tp_enabled(void);
void steer_apply_atom_tp(float* tp, int n, int Cp, cudaStream_t stream);
float* steer_clean_atom_tp(void);

int steer_conf_neutral_enabled(void);
float steer_conf_neutral_alpha(void);
int steer_conf_neutral_mode(void);
void steer_neutralize_conf_pair(void* pair, int n, int C, int pairDtype, cudaStream_t stream);
const uint8_t* steer_role_dev(void);
const int* steer_respos_dev(void);

// Wave 2 Next-Gen Steering Hooks (all default OFF -> 100% bit-exact parity)
// 1. Automatic Physical-sigma & Adaptive COM-Settling Schedule
float steer_until_sigma(void);
float steer_mid_sigma(void);
int steer_auto_sched_enabled(void);
float steer_auto_sched_tol(void);
float steer_auto_sched_min_sigma(void);
int steer_needs_clean_backup(void);
void steer_auto_sched_reset(void);
int steer_auto_sched_check(const float* d, float sigma, size_t atoms, int ns, cudaStream_t stream);

// Shared atom-level initializer for Wave 2 coordinate / auto-sched / funnel hooks
void steer_init_atoms(int tokens, int dense, const float* predMask, const int* refElement,
                      const int* atomNameChars, const int* asymId, const int* isLigand,
                      const int* residueIndex, cudaStream_t stream);

// 2. Rank #2: Direct 3D Coordinate-Space Tweedie Guidance on d (LL + vdW + Excl)
int steer_coord_enabled(void);
void steer_apply_coord_guidance(const float* dIn, float* dOut, float tHat, size_t atoms, int ns,
                                const int* motifSlots, const float* motifXyz, int motifCount,
                                cudaStream_t stream);

// 3. Rank #3: Pass-0 Auto-Fiedler Spectral Bisection + OPM & TriMul Cross-Domain Damping
int steer_auto_hinge_enabled(void);
void steer_auto_hinge_from_contacts(const float* contacts, int n, cudaStream_t stream);
int steer_opm_damping_enabled(void);
void steer_apply_opm_damp(void* pair, const void* zPre, int n, int C, int pairDtype,
                          cudaStream_t stream);
int steer_trimul_damping_enabled(void);
void steer_apply_trimul_damp(void* pair, const void* zPre, int n, int C, int pairDtype,
                             cudaStream_t stream);

// 4. Rank #8: Cross-Anchored Proximity Funnel Probe
float steer_funnel_sigma(void);
void steer_apply_funnel_probe(const float* dIn, float* dOut, float tHat, size_t atoms, int ns,
                              const int* motifSlots, const float* motifXyz, int motifCount,
                              cudaStream_t stream);

// 5. Pre-Diffusion t.pair Decoy-Patch Suppression & DistogramHead Auto-Branch
int steer_disto_branch_enabled(void);
int steer_disto_log_enabled(void);
int steer_pair_suppress_enabled(int pass, int lastPass);
void steer_disto_branch_from_contacts(const float* contacts, int n, int pass, cudaStream_t stream);
void steer_disto_log_from_contacts(const float* contacts, int n, int pass, int lastPass);
void steer_apply_pair_suppress(void* pair, int n, int C, int pairDtype, int pass, int lastPass,
                               cudaStream_t stream);
void steer_reinit_after_swap_batch(int nD, int dense, const int* asymId, const int* isLigand,
                                   const int* residueIndex, const float* refPos, const float* refMask,
                                   const float* predMask, const int* refElement, const int* refSpaceUid,
                                   const int* atomNameChars, cudaStream_t stream);

// 6. Adaptive Closed-Loop Release-on-Crossing / Plateau Thermostat (default OFF -> 100% bit-exact parity)
int steer_adaptive_release_enabled(int pass);
void steer_adaptive_release_check(const float* contacts, int n, int pass, int lastPass,
                                  cudaStream_t stream);
int steer_adaptive_should_stop(void);
int steer_adaptive_aborted(void);
int steer_adaptive_revert_action(void);
float steer_adaptive_peak_m_seed(void);
}
