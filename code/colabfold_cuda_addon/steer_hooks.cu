// Training-free conformational & small-molecule alt-pose steering hooks
// + GENIE matched-popcount random-mask control + KITE per-query omitted-mass audit.
// Compiled as standalone side .cu via scripts/fast_cu_relink.py (0 spills, 0 C751x).
#include "steer_hooks.h"

#include <cuda_bf16.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kClampBiasLog2 = 64.0f;

// ---------------------------------------------------------------------------
// Configuration (parsed lazily once from env vars; all default OFF -> 0-diff)
// ---------------------------------------------------------------------------
struct SteerCfg {
  bool inited = false;
  int spRandSeed = 0;
  int spAudit = 0;
  int spAuditRgStep = 8;

  int where = 0;              // bit 1 = trunk, bit 2 = diff
  int ppWhere = -1;           // -1 = inherit where; else bit 1 = trunk, bit 2 = diff (for protein<->protein)
  float repel = 0.0f;         // natural-log penalty for masked pocket <-> ligand
  float attract = 0.0f;       // optional natural-log bonus for attract pocket <-> ligand
  float plTemp = 1.0f;        // > 1.0 divides protein <-> ligand bias by plTemp
  float plDrop = 0.0f;        // (0, 1) patch dropout prob on protein <-> ligand
  float plDropPen = 12.0f;    // natural-log penalty for dropped patches
  float ppDrop = 0.0f;        // (0, 1) cross-component patch dropout prob on PP trunk
  float ppDropPen = 12.0f;    // natural-log penalty for dropped PP patches
  std::string compSpec;       // AF3_STEER_COMP_SPEC: semicolon-separated rigid chain groups (e.g. "A,B;C,D")
  int dropPerBlock = 0;       // 0 = consistent across 24 diff blocks per seed; 1 = per-block
  int patchSize = 16;         // contiguous protein residues per dropout patch
  float plTopSuppress = 0.0f; // (0, 1) auto top-bias protein residue fraction in diff TCACHE
  float plTopPen = 8.0f;      // penalty when plTopCap == 0
  int plTopCap = 1;           // 1 = clamp top residues down to (1-f) quantile instead of subtracting (v2-Final default: 1)
  float ppTopSuppress = 0.0f; // (0, 1) ToMA-inverse cross-chain PP focal-anchor suppression
  float ppTemp = 1.0f;        // > 1.0 divides long-range protein <-> protein bias by ppTemp
  int ppMinSep = 32;          // minimum |res_i - res_j| for intra-chain protein <-> protein steering (v2-Final default: W=32)
  int ppSameChainOnly = 0;    // 1 = restrict PP steering/damping to intra-chain (oligomer guard)
  float ppRepel = 0.0f;       // natural-log penalty for long-range protein <-> protein contacts touching ppResSpec
  int ppXor = 1;              // 1 = cross-boundary (inPp_i != inPp_j); 0 = (inPp_i || inPp_j)
  int ppGlobalTemp = 0;       // 1 = apply ppTemp globally; 2 = apply ppTemp to ppXor while ppRepel hits ppResB
  float llTemp = 1.0f;        // > 1.0 divides cross-ligand (asym_i != asym_j) bias by llTemp
  float llRepel = 0.0f;       // natural-log penalty subtracted from cross-ligand bias
  int diffMaxStep = 0;        // 0 or >=200 = no annealing; 1..199 = restore clean TCACHE at step+1
  int cleanConf = 1;          // 1 = never steer confidence.* blocks
  int verbose = 0;

  // Wave 1 Next-Gen Steering knobs (all default OFF)
  float sdeditSigma = 0.0f;   // > 0: SDEdit partial re-noise sigma (A) + native polish
  int sdeditStop = 200;       // Phase 1 stop step before SDEdit polish
  int chiralFix = 0;          // 1: analytical improper-dihedral chirality projection + 4A reflection
  float chiralEta = 0.75f;    // step size for chirality gradient descent (v2-Final default: 0.75)
  float chiralLo = 0.20f;     // lower sigma bound (A) for chirality projection (v2-Final default: 0.20)
  float chiralHi = 16.0f;     // upper sigma bound (A) for chirality projection (v2-Final default: 16.0)
  float chiralMaxDisp = 1.0f; // per-step max displacement (A) (v2-Final default: 1.0)
  int atomTp = 0;             // 1: synchronize AtomEncoder/AtomDecoder enc.tp steering
  int confNeutral = 0;        // 1: neutralize cross-entity trunk pair prior in ConfidenceHead
  float confAlpha = 0.0f;     // scaling factor for neutralized cross-entity srcPair channels
  float headCap = 0.0f;       // > 0: per-(block,head) peakedness cap kappa_target (log2 units, top-4/16 bounded)

  // Wave 2 / v2-Final Next-Gen Steering knobs (all default OFF -> 100% bit-exact parity)
  float untilSigma = 0.0f;    // > 0: auto-stop diffusion steering when sigma(t) <= untilSigma (auto 2.8A when diff enabled)
  bool untilSigmaExplicit = false;
  float midSigma = 0.0f;      // > untilSigma: 2-tier midpoint blend 0.5*(steered+clean) (e.g. 8.2A)
  int trunkMaxPass = 5;       // max recycle pass for trunk TriAttn & OPM damping (-1 = unlimited)
  int trunkBlkLo = 4;         // trunk pairformer block range [lo, hi)
  int trunkBlkHi = 42;
  int skipDiffB0 = 0;         // 1: skip diffusion block 0 (Boltz-2 guard)
  int skipDiffB78 = -1;       // -1: auto 1 on multi-chain/PP; 0/1: explicit override
  bool whereExplicit = false;
  bool chiralExplicit = false;
  bool trunkPlTempExplicit = false;
  int autoSched = 0;          // 1: adaptive COM-settling auto-stop
  float autoTol = 1.0f;       // COM displacement threshold (A)
  float autoMinSigma = 2.5f;  // hard sigma floor (A) for auto-stop
  int coordLl = 0;            // 1: pairwise inter-ligand heavy-atom + COM repulsion
  float coordLlK = 1.5f;
  float coordLlR = 3.4f;
  int coordVdw = 0;           // 1: soft P-L heavy-atom steric repulsion
  float coordVdwK = 1.0f;
  float coordVdwR = 2.35f;
  bool coordExclOn = false;   // <x,y,z,R>: flat-bottom spherical decoy exclusion
  float coordExclX = 0.0f, coordExclY = 0.0f, coordExclZ = 0.0f, coordExclR = 0.0f;
  float coordExclK = 1.0f;
  int autoHinge = 0;          // 1: Pass-0 Fiedler spectral bisection + OPM/TriMul cross-domain damping
  float opmGamma = 1.0f;      // default 0.35 when autoHinge=1
  int opmMinSep = 48;
  float trimulGamma = 1.0f;   // default 0.50 when autoHinge=1
  int trimulMaxPass = 5;      // passes 0..5 damped, 6..10 restored to 1.0
  float trunkPlTemp = 0.0f;   // > 0: override plTemp in trunk only
  float diffPlTemp = 0.0f;    // > 0: override plTemp in diffusion only
  float funnelSigma = 0.0f;   // > 0: cross-anchored proximity funnel probe while sigma > funnelSigma
  float funnelK = 0.5f;
  float funnelTol = 5.0f;

  // Pre-diffusion pair suppression & distogram branching knobs (all default OFF -> 100% bit-exact parity)
  float pairSuppressAlpha = -999.0f; // >= -10.0: multiply decoy-patch t.pair channels by alpha in afterPass
  int pairSuppressMinPass = 1;
  int pairSuppressMaxPass = 100;
  int distoBranch = 0;               // 1: Pass-2 DistogramHead auto-masking of decoy patch
  float distoThr = 0.18f;
  int distoTopK = 28;
  int distoLog = 0;                  // 1: log Pass-1 vs lastPass DistogramHead decoy/alt probabilities
  float coordLlComR = 5.2f;          // <= 0: skip COM repulsion, rely on atom-level COORD_LL
  bool coordVdwRExplicit = false;
  int opmMaxPass = -1;               // -1 = all passes (Wave 2 default)
  int hingeGuard = 1;                // 0 = disable intra-domain guard in auto_hinge
  bool chiralLoExplicit = false;
  bool trunkMaxPassExplicit = false;
  bool trunkBlksExplicit = false;
  std::string ppInertResSpec;        // AF3_STEER_PP_INERT_RES (e.g. CH1/CL constant domains)

  // Tier-2 Direct 2D Pair-Attention Bias (all default OFF -> 100% bit-exact parity)
  std::string bias2dBin;             // AF3_STEER_BIAS2D_BIN: raw row-major [N, N] IEEE FP16
  float bias2dScale = 1.0f;          // AF3_STEER_BIAS2D_SCALE
  int bias2dPassLo = 0;              // AF3_STEER_BIAS2D_PASS (lo:hi, default 0:2)
  int bias2dPassHi = 2;
  int bias2dPassHiOrig = 2;
  int bias2dDiff = 0;                // AF3_STEER_BIAS2D_DIFF (0/1, default 0)

  // Adaptive Closed-Loop Release-on-Crossing / Plateau Thermostat (100% OFF unless enabled)
  int adaptRelease = 0;              // AF3_STEER_ADAPT_RELEASE (default 0)
  std::string adaptMode;             // AF3_STEER_ADAPT_MODE ("universal", "plateau", or threshold)
  float adaptSeedThresh = 0.45f;     // AF3_STEER_ADAPT_SEED_THRESH (default 0.45)
  float adaptFenceMax = 0.15f;       // AF3_STEER_ADAPT_FENCE_MAX (default 0.15)
  int adaptMinPass = 0;              // AF3_STEER_ADAPT_MIN_PASS (default 0)
  int adaptScout = 0;                // AF3_STEER_ADAPT_SCOUT (default 0)
  int adaptRevertSnap = 0;           // AF3_STEER_ADAPT_REVERT_SNAP (default 0)
  int adaptCapPairs = 0;             // AF3_STEER_ADAPT_CAP_PAIRS (0 = auto 5*min_side_tokens)
  std::string diagJson;              // AF3_STEER_DIAG_JSON: path to emit thermostat_trace.json

  std::string maskResSpec;
  std::string attractResSpec;
  std::string ppResSpec;
  std::string ppResBSpec;
  std::string ligAsymSpec;
  std::string coordExclRef;
  std::string funnelRef;
  std::string funnelAnchorSpec;
  std::string funnelMobileSpec;
};

static SteerCfg g_cfg;

static int parseWhereStr(const char* s) {
  if (!s || !*s) return 0;
  if (!strcmp(s, "trunk")) return 1;
  if (!strcmp(s, "diff")) return 2;
  if (!strcmp(s, "both")) return 3;
  return atoi(s);
}

static int parseWhereEnv() {
  if (const char* s = getenv("AF3_STEER_WHERE")) return parseWhereStr(s);
  if (const char* s = getenv("AF3_STEER_SITE")) return parseWhereStr(s);
  return 0;
}

static int effectivePpWhere(const SteerCfg& c) {
  return (c.ppWhere >= 0) ? c.ppWhere : c.where;
}

static const SteerCfg& cfg() {
  if (!g_cfg.inited) {
    g_cfg.inited = true;
    if (const char* s = getenv("AF3_FL_SP_RAND")) g_cfg.spRandSeed = atoi(s);
    if (const char* s = getenv("AF3_FL_SP_AUDIT_MASS")) g_cfg.spAudit = atoi(s);
    if (const char* s = getenv("AF3_FL_SP_AUDIT_STEP")) g_cfg.spAuditRgStep = std::max(1, atoi(s));

    g_cfg.where = parseWhereEnv();
    g_cfg.whereExplicit = (getenv("AF3_STEER_WHERE") != nullptr || getenv("AF3_STEER_SITE") != nullptr);
    if (const char* s = getenv("AF3_STEER_PP_WHERE")) g_cfg.ppWhere = parseWhereStr(s);
    if (const char* s = getenv("AF3_STEER_MASK_RES")) g_cfg.maskResSpec = s;
    if (const char* s = getenv("AF3_STEER_ATTRACT_RES")) g_cfg.attractResSpec = s;
    if (const char* s = getenv("AF3_STEER_PP_RES")) g_cfg.ppResSpec = s;
    if (const char* s = getenv("AF3_STEER_PP_RES_B")) g_cfg.ppResBSpec = s;
    else if (const char* s = getenv("AF3_STEER_PP_MASK_B")) g_cfg.ppResBSpec = s;
    if (const char* s = getenv("AF3_STEER_LIG_ASYM")) g_cfg.ligAsymSpec = s;
    if (const char* s = getenv("AF3_STEER_REPEL")) g_cfg.repel = (float)atof(s);
    else if (const char* s = getenv("AF3_STEER_PENALTY")) g_cfg.repel = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_ATTRACT")) g_cfg.attract = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PL_TEMP")) g_cfg.plTemp = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PL_DROP")) g_cfg.plDrop = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PL_DROP_PEN")) g_cfg.plDropPen = (float)atof(s);
    else if (g_cfg.repel > 0.0f) g_cfg.plDropPen = g_cfg.repel;
    if (const char* s = getenv("AF3_STEER_PP_DROP")) g_cfg.ppDrop = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PP_DROP_PEN")) g_cfg.ppDropPen = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COMP_SPEC")) g_cfg.compSpec = s;
    if (const char* s = getenv("AF3_STEER_DROP_PER_BLOCK")) g_cfg.dropPerBlock = atoi(s);
    if (const char* s = getenv("AF3_STEER_PATCH_SIZE")) g_cfg.patchSize = std::max(1, atoi(s));
    if (const char* s = getenv("AF3_STEER_PL_TOP_SUPPRESS")) g_cfg.plTopSuppress = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PP_TOP_SUPPRESS")) g_cfg.ppTopSuppress = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_TOP_PENALTY")) g_cfg.plTopPen = (float)atof(s);
    else if (g_cfg.repel > 0.0f) g_cfg.plTopPen = g_cfg.repel;
    if (const char* s = getenv("AF3_STEER_TOP_CAP")) g_cfg.plTopCap = atoi(s);
    if (const char* s = getenv("AF3_STEER_PP_TEMP")) g_cfg.ppTemp = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PP_MINSEP")) g_cfg.ppMinSep = std::max(1, atoi(s));
    if (const char* s = getenv("AF3_STEER_PP_SAME_CHAIN_ONLY")) g_cfg.ppSameChainOnly = atoi(s);
    if (const char* s = getenv("AF3_STEER_PP_REPEL")) g_cfg.ppRepel = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PP_XOR")) g_cfg.ppXor = atoi(s);
    if (const char* s = getenv("AF3_STEER_PP_GLOBAL_TEMP")) g_cfg.ppGlobalTemp = atoi(s);
    if (const char* s = getenv("AF3_STEER_LL_TEMP")) g_cfg.llTemp = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_LL_REPEL")) g_cfg.llRepel = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_DIFF_MAXSTEP")) g_cfg.diffMaxStep = atoi(s);
    else if (const char* s = getenv("AF3_STEER_END_STEP")) g_cfg.diffMaxStep = atoi(s);
    if (const char* s = getenv("AF3_STEER_CLEAN_CONF")) g_cfg.cleanConf = atoi(s);
    if (const char* s = getenv("AF3_STEER_VERBOSE")) g_cfg.verbose = atoi(s);
    if (const char* s = getenv("AF3_STEER_SDEDIT_SIGMA")) g_cfg.sdeditSigma = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_SDEDIT_STOP")) g_cfg.sdeditStop = std::max(1, atoi(s));
    if (const char* s = getenv("AF3_STEER_CHIRAL_FIX")) { g_cfg.chiralFix = atoi(s); g_cfg.chiralExplicit = true; }
    if (const char* s = getenv("AF3_STEER_CHIRAL_ETA")) g_cfg.chiralEta = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_CHIRAL_LO")) { g_cfg.chiralLo = (float)atof(s); g_cfg.chiralLoExplicit = true; }
    if (const char* s = getenv("AF3_STEER_CHIRAL_HI")) g_cfg.chiralHi = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_CHIRAL_MAXDISP")) g_cfg.chiralMaxDisp = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_ATOM_TP")) g_cfg.atomTp = atoi(s);
    if (const char* s = getenv("AF3_STEER_CONF_NEUTRAL")) g_cfg.confNeutral = atoi(s);
    if (const char* s = getenv("AF3_STEER_CONF_ALPHA")) g_cfg.confAlpha = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_HEAD_CAP")) g_cfg.headCap = (float)atof(s);

    // Wave 2 / v2-Final env vars
    if (const char* s = getenv("AF3_STEER_UNTIL_SIGMA")) { g_cfg.untilSigma = (float)atof(s); g_cfg.untilSigmaExplicit = true; }
    if (const char* s = getenv("AF3_STEER_MID_SIGMA")) g_cfg.midSigma = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_TRUNK_MAXPASS")) { g_cfg.trunkMaxPass = atoi(s); g_cfg.trunkMaxPassExplicit = true; }
    if (const char* s = getenv("AF3_STEER_TRUNK_BLKS")) {
      int lo = 4, hi = 42;
      if (sscanf(s, "%d:%d", &lo, &hi) == 2 && hi > lo) { g_cfg.trunkBlkLo = lo; g_cfg.trunkBlkHi = hi; g_cfg.trunkBlksExplicit = true; }
    }
    if (const char* s = getenv("AF3_STEER_SKIP_DIFF_B0")) g_cfg.skipDiffB0 = atoi(s);
    if (const char* s = getenv("AF3_STEER_SKIP_DIFF_B78")) g_cfg.skipDiffB78 = atoi(s);
    if (const char* s = getenv("AF3_STEER_AUTO_SCHED")) g_cfg.autoSched = atoi(s);
    if (const char* s = getenv("AF3_STEER_AUTO_TOL")) g_cfg.autoTol = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_AUTO_MIN_SIGMA")) g_cfg.autoMinSigma = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COORD_LL")) g_cfg.coordLl = atoi(s);
    if (const char* s = getenv("AF3_STEER_COORD_LL_K")) g_cfg.coordLlK = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COORD_LL_R")) g_cfg.coordLlR = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COORD_VDW")) g_cfg.coordVdw = atoi(s);
    if (const char* s = getenv("AF3_STEER_COORD_VDW_K")) g_cfg.coordVdwK = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COORD_VDW_R")) { g_cfg.coordVdwR = (float)atof(s); g_cfg.coordVdwRExplicit = true; }
    if (const char* s = getenv("AF3_STEER_COORD_LL_COM_R")) g_cfg.coordLlComR = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COORD_EXCL")) {
      float ex = 0, ey = 0, ez = 0, er = 0;
      if (sscanf(s, "%f,%f,%f,%f", &ex, &ey, &ez, &er) == 4 && er > 0.0f) {
        g_cfg.coordExclOn = true;
        g_cfg.coordExclX = ex; g_cfg.coordExclY = ey; g_cfg.coordExclZ = ez; g_cfg.coordExclR = er;
      }
    }
    if (const char* s = getenv("AF3_STEER_COORD_EXCL_K")) g_cfg.coordExclK = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_COORD_EXCL_REF")) g_cfg.coordExclRef = s;
    if (const char* s = getenv("AF3_STEER_AUTO_HINGE")) g_cfg.autoHinge = atoi(s);
    if (g_cfg.autoHinge) {
      g_cfg.opmGamma = 0.35f;
      g_cfg.trimulGamma = 0.50f;
    }
    if (const char* s = getenv("AF3_STEER_OPM_GAMMA")) g_cfg.opmGamma = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_OPM_MINSEP")) g_cfg.opmMinSep = std::max(1, atoi(s));
    if (const char* s = getenv("AF3_STEER_TRIMUL_GAMMA")) g_cfg.trimulGamma = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_TRIMUL_MAXPASS")) g_cfg.trimulMaxPass = atoi(s);
    if (const char* s = getenv("AF3_STEER_TRUNK_TEMP")) { g_cfg.trunkPlTemp = (float)atof(s); g_cfg.trunkPlTempExplicit = true; }
    if (const char* s = getenv("AF3_STEER_DIFF_TEMP")) g_cfg.diffPlTemp = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_FUNNEL_SIGMA")) g_cfg.funnelSigma = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_FUNNEL_K")) g_cfg.funnelK = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_FUNNEL_TOL")) g_cfg.funnelTol = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_FUNNEL_REF")) g_cfg.funnelRef = s;
    if (const char* s = getenv("AF3_STEER_FUNNEL_ANCHOR")) g_cfg.funnelAnchorSpec = s;
    if (const char* s = getenv("AF3_STEER_FUNNEL_MOBILE")) g_cfg.funnelMobileSpec = s;

    // Pre-diffusion pair suppression, 2D pair bias, and adaptive thermostat env vars
    if (const char* s = getenv("AF3_STEER_PAIR_SUPPRESS")) g_cfg.pairSuppressAlpha = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_PAIR_SUPPRESS_PASS")) {
      int lo = 1, hi = 100;
      if (sscanf(s, "%d:%d", &lo, &hi) == 2) { g_cfg.pairSuppressMinPass = lo; g_cfg.pairSuppressMaxPass = hi; }
    }
    if (const char* s = getenv("AF3_STEER_DISTO_BRANCH")) g_cfg.distoBranch = atoi(s);
    if (const char* s = getenv("AF3_STEER_DISTO_THR")) g_cfg.distoThr = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_DISTO_TOPK")) g_cfg.distoTopK = std::max(1, atoi(s));
    if (const char* s = getenv("AF3_STEER_DISTO_LOG")) g_cfg.distoLog = atoi(s);
    if (const char* s = getenv("AF3_STEER_OPM_MAXPASS")) g_cfg.opmMaxPass = atoi(s);
    if (const char* s = getenv("AF3_STEER_HINGE_GUARD")) g_cfg.hingeGuard = atoi(s);
    if (const char* s = getenv("AF3_STEER_PP_INERT_RES")) g_cfg.ppInertResSpec = s;
    if (const char* s = getenv("AF3_STEER_BIAS2D_BIN")) g_cfg.bias2dBin = s;
    if (const char* s = getenv("AF3_STEER_BIAS2D_SCALE")) g_cfg.bias2dScale = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_BIAS2D_PASS")) {
      int lo = 0, hi = 2;
      if (sscanf(s, "%d:%d", &lo, &hi) == 2 && hi >= lo) { g_cfg.bias2dPassLo = lo; g_cfg.bias2dPassHi = hi; }
    }
    g_cfg.bias2dPassHiOrig = g_cfg.bias2dPassHi;
    if (const char* s = getenv("AF3_STEER_BIAS2D_DIFF")) g_cfg.bias2dDiff = atoi(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_RELEASE")) g_cfg.adaptRelease = atoi(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_MODE")) g_cfg.adaptMode = s;
    if (const char* s = getenv("AF3_STEER_ADAPT_SEED_THRESH")) g_cfg.adaptSeedThresh = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_FENCE_MAX")) g_cfg.adaptFenceMax = (float)atof(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_MIN_PASS")) g_cfg.adaptMinPass = atoi(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_SCOUT")) g_cfg.adaptScout = atoi(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_REVERT_SNAP")) g_cfg.adaptRevertSnap = atoi(s);
    if (const char* s = getenv("AF3_STEER_ADAPT_CAP_PAIRS")) g_cfg.adaptCapPairs = std::max(0, atoi(s));
    if (const char* s = getenv("AF3_STEER_DIAG_JSON")) g_cfg.diagJson = s;
    if (g_cfg.chiralFix && !g_cfg.chiralLoExplicit) g_cfg.chiralLo = 0.02f;
  }
  return g_cfg;
}

static bool hasAnyPlOpTrunk(const SteerCfg& c) {
  const float t = (c.trunkPlTemp > 0.0f) ? c.trunkPlTemp : c.plTemp;
  return ((!c.maskResSpec.empty() || c.distoBranch != 0) && c.repel != 0.0f) ||
         (!c.attractResSpec.empty() && c.attract != 0.0f) ||
         (fabsf(t - 1.0f) > 1e-5f) ||
         (c.plDrop > 0.0f) ||
         (c.plTopSuppress > 0.0f);
}

static bool hasAnyPlOpDiff(const SteerCfg& c) {
  const float t = (c.diffPlTemp > 0.0f) ? c.diffPlTemp : c.plTemp;
  return ((!c.maskResSpec.empty() || c.distoBranch != 0) && c.repel != 0.0f) ||
         (!c.attractResSpec.empty() && c.attract != 0.0f) ||
         (fabsf(t - 1.0f) > 1e-5f) ||
         (c.plDrop > 0.0f) ||
         (c.plTopSuppress > 0.0f);
}

static bool hasAnyPlOp(const SteerCfg& c) {
  return hasAnyPlOpTrunk(c) || hasAnyPlOpDiff(c);
}

static bool hasAnyPpOp(const SteerCfg& c) {
  return (fabsf(c.ppTemp - 1.0f) > 1e-5f) ||
         (!c.ppResSpec.empty() && c.ppRepel != 0.0f) ||
         (!c.ppResSpec.empty() && !c.attractResSpec.empty() && c.attract != 0.0f && c.ligAsymSpec == "NONE") ||
         (c.ppTopSuppress > 0.0f) ||
         (c.ppDrop > 0.0f) ||
         !c.ppInertResSpec.empty();
}

static bool hasAnyLlOp(const SteerCfg& c) {
  return (fabsf(c.llTemp - 1.0f) > 1e-5f) || (c.llRepel != 0.0f);
}

// ---------------------------------------------------------------------------
// Per-fold persistent device state (allocated outside CUDA graph capture)
// ---------------------------------------------------------------------------
struct AuditBucket {
  unsigned long long count;
  unsigned long long countR0;
  unsigned long long countR123;
  unsigned long long gt30;
  unsigned long long gt50;
  unsigned long long gt90;
  unsigned long long sumEpsFixed;
  unsigned long long sumEpsR0Fixed;
  unsigned long long sumEpsR123Fixed;
  unsigned long long sumKeepFixed;
  unsigned int maxEpsBits;
  unsigned int _pad;
  unsigned long long hist[101];
};

struct AuditDeviceBuf {
  AuditBucket b[2]; // 0 = FRESH, 1 = REUSED
};

struct SteerState {
  int n = 0;
  uint64_t foldSeed = 0;
  uint64_t batchSeed = 0;
  int passIdx = 0;
  bool suppressTrunk = false;
  bool suppressDiff = false;
  int nMasked = 0;
  int nAttract = 0;
  int nPpRes = 0;
  int nPpResB = 0;
  int nPpInert = 0;
  int nLigand = 0;
  int nAnyLigand = 0;
  int nProt = 0;
  int nChains = 0;

  std::vector<uint8_t> hRole;   // bits 0..1: 0=prot/unsteered_lig, 1=masked_prot, 2=steered_lig, 3=attract_prot; bit 2 (4): pp_res; bit 3 (8): pp_res_b; bit 4 (16): any_ligand
  std::vector<int> hAsym;
  std::vector<int> hResIdx;
  std::vector<int> hResPos;     // asym * 65536 + resIdx (same-chain |pos_i - pos_j| == |res_i - res_j|)
  std::vector<int> hCompId;     // rigid subunit component ID per token (from AF3_STEER_COMP_SPEC)

  uint8_t* dRole = nullptr;
  int* dResPos = nullptr;
  int* dCompId = nullptr;
  int dRoleCap = 0;

  int* dPassIdx = nullptr;
  int* dHasPpResB = nullptr;
  int* dBias2dPassHi = nullptr;

  half* dCleanBiasHalf = nullptr;
  size_t dCleanBiasCap = 0;
  bool cleanSaved = false;

  uint32_t* dResScoresU32 = nullptr;
  int dResScoresCap = 0;
  uint8_t* dAutoMask = nullptr;
  int dAutoMaskCap = 0;

  // v2-Final: Intra-domain Pass-0 cp0>0.20 + DIAG=2 guard
  uint8_t* dIntraGuard = nullptr;
  size_t dIntraGuardCap = 0;
  bool hasIntraGuard = false;

  // Direct 2D Pair-Attention Bias [N, N] FP16 (allocated/copied ONCE in steer_init_fold)
  half* dPairBias2D = nullptr;
  size_t dPairBias2DCap = 0;
  bool hasPairBias2D = false;
  std::vector<float> hBias2D;
  std::vector<size_t> posIdx;
  std::vector<float> posW;
  double posWSum = 0.0;
  int adaptEffCap = 0;
  std::vector<size_t> negIdx;
  std::vector<uint8_t> negMask;
  bool adaptReleased = false;
  int adaptReleasePass = -1;
  bool adaptStopNow = false;
  bool adaptAborted = false;
  int adaptRevertAction = 0;
  float adaptReleaseMSeed = 0.0f;
  std::vector<float> adaptMSeedHist;
  std::vector<float> adaptMSeedBarHist;
  std::vector<float> adaptDpHist;
  std::vector<float> adaptPrevCp;

  // Lightweight host-RAM thermostat telemetry (emitted via AF3_STEER_DIAG_JSON)
  struct DiagPassRec {
    int pass = 0;
    char stage = 'A';
    int clean = 0;
    float mwCap = 0.0f;
    float mwRaw = 0.0f;
    float mwBar = 0.0f;
    float mNegMean = 0.0f;
    float mNegMax = 0.0f;
    float mAltMax = 0.0f;
  };
  struct DiagPairRec {
    int i = 0;
    int j = 0;
    int asymI = 1;
    int resI = 1;
    int asymJ = 1;
    int resJ = 1;
    float p = 0.0f;
    float b = 0.0f;
  };
  std::vector<DiagPassRec> diagPasses;
  std::vector<DiagPairRec> diagKf0;
  std::vector<DiagPairRec> diagKfPStar;
  std::vector<DiagPairRec> diagKfRStop;
  std::string diagStopReason;
  bool diagWritten = false;

  // Rank #4A: Clean enc.tp backup for SDEdit / anneal restore
  float* dCleanTp = nullptr;
  size_t dCleanTpCap = 0;
  bool cleanTpSaved = false;

  // Rank #5: Per-(block,head) peakedness scales
  float* dHeadScale = nullptr;
  int dHeadScaleCap = 0;
  float* dHeadKappa = nullptr;

  // Rank #1B: Analytical ligand chirality centers + 4A plane reflection
  int* dChiralCenters = nullptr;
  float* dChiralAngles = nullptr;
  int* dChiralReflectCorner = nullptr;
  int* dChiralOffsets = nullptr;
  int* dChiralEntries = nullptr;
  int* dChiralActive = nullptr;
  int chiralCount = 0;
  int chiralActiveCount = 0;
  int chiralAtoms = 0;
  float lastChiralTHat = 1e9f;
  uint8_t chiralReflectMask = 0;

  // Wave 2: Atom-level state for coord guidance, auto-sched, and funnel probe
  int atomCount = 0;
  int* dProtHeavy = nullptr;
  int nProtHeavy = 0;
  int* dLigHeavy = nullptr;
  int* dLigHeavyAsym = nullptr;
  int nLigHeavy = 0;
  int* dPpiMobHeavy = nullptr;
  int nPpiMobHeavy = 0;
  int* dPpiAncHeavy = nullptr;
  int nPpiAncHeavy = 0;
  int* dSteeredAtoms = nullptr;
  int nSteeredAtoms = 0;
  int* dLigChainOff = nullptr;
  int* dLigChainAtoms = nullptr;
  int nLigChains = 0;
  float* dComScratch = nullptr;
  int dComScratchCap = 0;
  float* dForceScratch = nullptr;
  size_t dForceScratchCap = 0;

  std::vector<float> hPrevCom;
  bool hasPrevCom = false;
  int settledSteps = 0;
  int autoSchedStep = 0;

  std::vector<int> hAnchorSlots;
  std::vector<float> hAnchorRefXyz;
  std::vector<int> hMobileSlots;
  std::vector<int> hSteeredHost;
  float hMobileRefCom[3] = {0.0f, 0.0f, 0.0f};
  bool hasMobileRefCom = false;

  bool autoHingeDone = false;

  AuditDeviceBuf* dAudit = nullptr;
  unsigned long long trunkCalls = 0;
  unsigned long long diffPrepCalls = 0;
  unsigned long long diffRestoreCalls = 0;
  unsigned long long randCalls = 0;
  unsigned long long chiralCalls = 0;
  unsigned long long atomTpCalls = 0;
  unsigned long long coordCalls = 0;
  unsigned long long funnelCalls = 0;
  unsigned long long opmDampCalls = 0;
  unsigned long long triMulDampCalls = 0;
};

static SteerState g_st;

struct ResRange {
  int asym; // 0 = any polymer chain, >= 1 = specific 1-based asymId
  int lo;
  int hi;
};

static std::vector<ResRange> parseResSpec(const std::string& spec) {
  std::vector<ResRange> out;
  if (spec.empty()) return out;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string::npos) comma = spec.size();
    std::string tok = spec.substr(pos, comma - pos);
    pos = comma + 1;
    // trim whitespace
    size_t a = 0, b = tok.size();
    while (a < b && std::isspace((unsigned char)tok[a])) ++a;
    while (b > a && std::isspace((unsigned char)tok[b - 1])) --b;
    tok = tok.substr(a, b - a);
    if (tok.empty()) continue;

    int asym = 0;
    size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      std::string cs = tok.substr(0, colon);
      tok = tok.substr(colon + 1);
      if (cs.size() == 1 && std::isalpha((unsigned char)cs[0])) {
        char ch = (char)std::toupper((unsigned char)cs[0]);
        asym = (ch - 'A') + 1;
      } else {
        int v = atoi(cs.c_str());
        asym = (v <= 0) ? 1 : v;
      }
      if (tok.empty() || tok == "*") {
        out.push_back({asym, 0, 1000000000});
        continue;
      }
    } else if (tok.size() == 1 && std::isalpha((unsigned char)tok[0])) {
      char ch = (char)std::toupper((unsigned char)tok[0]);
      out.push_back({(ch - 'A') + 1, 0, 1000000000});
      continue;
    }
    size_t dash = tok.find('-');
    int lo = 0, hi = 0;
    if (dash != std::string::npos) {
      lo = atoi(tok.substr(0, dash).c_str());
      hi = atoi(tok.substr(dash + 1).c_str());
    } else {
      lo = hi = atoi(tok.c_str());
    }
    if (hi < lo) std::swap(lo, hi);
    out.push_back({asym, lo, hi});
  }
  return out;
}

static std::vector<int> parseAsymSet(const std::string& spec) {
  std::vector<int> out;
  if (spec.empty()) return out;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string::npos) comma = spec.size();
    std::string tok = spec.substr(pos, comma - pos);
    pos = comma + 1;
    size_t a = 0, b = tok.size();
    while (a < b && std::isspace((unsigned char)tok[a])) ++a;
    while (b > a && std::isspace((unsigned char)tok[b - 1])) --b;
    tok = tok.substr(a, b - a);
    if (tok.empty()) continue;
    int asym = 0;
    if (tok.size() == 1 && std::isalpha((unsigned char)tok[0])) {
      asym = (std::toupper((unsigned char)tok[0]) - 'A') + 1;
    } else {
      asym = atoi(tok.c_str());
    }
    if (asym > 0) out.push_back(asym);
  }
  return out;
}

static bool matchAsymSet(const std::vector<int>& set, int asym) {
  for (int v : set) if (v == asym) return true;
  return false;
}

static bool matchRanges(const std::vector<ResRange>& rs, int asym, int resIdx) {
  for (const auto& r : rs) {
    if (r.asym != 0 && r.asym != asym) continue;
    if (resIdx >= r.lo && resIdx <= r.hi) return true;
  }
  return false;
}

static uint32_t fnv1a32(const char* s) {
  uint32_t h = 2166136261u;
  if (!s) return h;
  while (*s) {
    h ^= (uint8_t)(*s++);
    h *= 16777619u;
  }
  return h;
}

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x85ebca6bu;
  x ^= x >> 13;
  x *= 0xc2b2ae35u;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ float decodeE4M3(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  uint16_t packed = (uint16_t)b;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(packed));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  return __low2float(hh);
#else
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 15;
  const int mant = b & 7;
  if (exp == 15 && mant == 7) return nanf("");
  float v = (exp == 0) ? ldexpf((float)mant, -9) : ldexpf((float)(8 + mant), exp - 10);
  return sign ? -v : v;
#endif
}

__device__ __forceinline__ float warpSum32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float warpMax32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ uint32_t warpMaxU32(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(v));
  return r;
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
    if (o > v) v = o;
  }
  return v;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1: Control A1 — GENIE exact matched-popcount randomizer on spBuf
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) steerRandSpMasksK(
    uint32_t* __restrict__ spBuf,
    const int* __restrict__ dPassIdx,
    int n, int heads, int itemKind, int spDiag,
    uint32_t shKey, uint32_t shAll, int spSlot, uint32_t randSeed) {
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g8 = (int)blockIdx.x;
  const int h = (int)blockIdx.y;
  const int tiles = (n + 63) / 64;
  const int nLiveHf = (8 * g8 + 4 < n) ? 2 : 1;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const bool forceLast = (((n - 1) % 64) + 1) <= 48;
  uint32_t* itemMaskG = spBuf + 16;
  const uint32_t passU = dPassIdx ? (uint32_t)(*dPassIdx) : 0u;

  int nItems = 0, nTrip = 0, nPair = 0;
  if (itemKind == 0) {
    nPair = (3 - (tiles % 3)) % 3;
    nTrip = (tiles - 2 * nPair) / 3;
    nItems = nTrip + nPair;
  } else if (itemKind == 1) {
    nPair = (4 - (tiles % 4)) % 4;
    nTrip = (tiles - 3 * nPair) / 4;
    nItems = nTrip + nPair;
  } else {
    nTrip = tiles / 4;
    nItems = nTrip + 1;
  }

  auto randomizeOne = [&](uint32_t mSoft, uint32_t fMask, bool all, uint32_t hSeed) -> uint32_t {
    mSoft &= fullM;
    if (all || mSoft == fullM) return mSoft;
    const int kTarget = __popc(mSoft);
    uint32_t m = fMask & fullM;
    if (__popc(m) >= kTarget) return m;
    uint32_t avail = fullM & ~m;
    uint32_t key = 0u;
    if (lane < tiles && ((avail >> lane) & 1u) != 0u) {
      key = mix32(hSeed ^ ((uint32_t)lane * 0x9e3779b1u)) | 1u;
    }
    int cur = __popc(m);
    while (cur < kTarget && avail != 0u) {
      const uint32_t best = warpMaxU32(key);
      if (best == 0u) break;
      const uint32_t tie = __ballot_sync(0xffffffffu, key == best && lane < tiles && ((avail >> lane) & 1u) != 0u);
      if (tie == 0u) break;
      const int pick = __ffs((int)tie) - 1;
      m |= (1u << pick);
      avail &= ~(1u << pick);
      if (lane == pick) key = 0u;
      ++cur;
    }
    return m & fullM;
  };

  for (int it = warp; it < nItems; it += 8) {
    int qt0 = 0, nq = 0;
    bool isP8 = false;
    if (itemKind == 0) {
      if (it < nTrip) { qt0 = it * 3; nq = 3; }
      else { qt0 = nTrip * 3 + (it - nTrip) * 2; nq = 2; }
    } else if (itemKind == 1) {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else { qt0 = nTrip * 4 + (it - nTrip) * 3; nq = 3; }
    } else if (itemKind == 2) {
      if (it < nTrip) { qt0 = it * 4; nq = 4; }
      else { qt0 = nTrip * 4; nq = tiles - qt0; isP8 = true; }
    } else {
      if (it < nTrip - 1) { qt0 = it * 4; nq = 4; }
      else if (it == nTrip - 1) { qt0 = (nTrip - 1) * 4; nq = 2; isP8 = true; }
      else { qt0 = tiles - 3; nq = 3; }
    }

    uint32_t fBase = shKey, qBits = 0u;
    for (int q = qt0; q < qt0 + nq && q < tiles; ++q) {
      qBits |= (1u << q);
      if (spDiag & 1) fBase |= (1u << q);
      if (spDiag & 4) {
        if (q > 0) fBase |= (1u << (q - 1));
        if (q + 1 < tiles) fBase |= (1u << (q + 1));
      }
    }
    const uint32_t rBits = (1u << ((8 * g8) >> 6)) | ((8 * g8 + 4 < n) ? (1u << ((8 * g8 + 4) >> 6)) : 0u);
    const bool all = ((qBits | rBits) & shAll) != 0u;
    if (forceLast) fBase |= (1u << (tiles - 1));

    if (isP8) {
      uint32_t fMask = fBase;
      if (spDiag & 2) {
        const int rt0 = (8 * g8) >> 6;
        if (rt0 < tiles) fMask |= (1u << rt0);
        if (spDiag & 8) { if (rt0 > 0) fMask |= (1u << (rt0 - 1)); if (rt0 + 1 < tiles) fMask |= (1u << (rt0 + 1)); }
        if (8 * g8 + 4 < n) {
          const int rt1 = (8 * g8 + 4) >> 6;
          if (rt1 < tiles) fMask |= (1u << rt1);
          if (spDiag & 8) { if (rt1 > 0) fMask |= (1u << (rt1 - 1)); if (rt1 + 1 < tiles) fMask |= (1u << (rt1 + 1)); }
        }
      }
      const uint32_t mSoft = itemMaskG[((2 * g8) * heads + h) * 32 + qt0];
      const uint32_t hSeed = mix32(randSeed ^ (passU * 0x27d4eb2du) ^ ((uint32_t)spSlot * 0x165667b1u) ^
                                   ((uint32_t)g8 * 0xd3a2646cu) ^ ((uint32_t)h * 0xfd7046c5u) ^ ((uint32_t)qt0 * 0xb55a4f09u));
      const uint32_t mRand = randomizeOne(mSoft, fMask, all, hSeed);
      if (lane == 0) {
        for (int hf = 0; hf < nLiveHf; ++hf) {
          uint32_t* dst = itemMaskG + ((2 * g8 + hf) * heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = mRand;
        }
      }
    } else {
      for (int hf = 0; hf < nLiveHf; ++hf) {
        const int rg = 2 * g8 + hf;
        uint32_t fMask = fBase;
        if (spDiag & 2) {
          const int rt = (rg * 4) >> 6;
          if (rt < tiles) fMask |= (1u << rt);
          if (spDiag & 8) { if (rt > 0) fMask |= (1u << (rt - 1)); if (rt + 1 < tiles) fMask |= (1u << (rt + 1)); }
        }
        const uint32_t mSoft = itemMaskG[(rg * heads + h) * 32 + qt0];
        const uint32_t hSeed = mix32(randSeed ^ (passU * 0x27d4eb2du) ^ ((uint32_t)spSlot * 0x165667b1u) ^
                                     ((uint32_t)rg * 0xd3a2646cu) ^ ((uint32_t)h * 0xfd7046c5u) ^ ((uint32_t)qt0 * 0xb55a4f09u));
        const uint32_t mRand = randomizeOne(mSoft, fMask, all, hSeed);
        if (lane == 0) {
          uint32_t* dst = itemMaskG + (rg * heads + h) * 32;
          for (int q = qt0; q < qt0 + nq && q < tiles; ++q) dst[q] = mRand;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Control A2 — KITE exact per-query omitted-mass audit (FRESH vs REUSED)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) steerAuditSpMassK(
    const uint8_t* __restrict__ qU8,
    const uint8_t* __restrict__ kU8,
    const half* __restrict__ rawBias,
    const uint32_t* __restrict__ spBuf,
    AuditBucket* __restrict__ outBkt,
    int n, int heads, int biasD0, int biasD1, int biasT,
    int qLayout, int kT, int kvRg4, float qkScaleLog2,
    int is8, int rgStep) {
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rowSlot = (int)blockIdx.x;
  const int rg = (rowSlot >> 2) * rgStep;
  const int r4 = rowSlot & 3;
  const int row = rg * 4 + r4;
  const int h = (int)blockIdx.y;
  if (row >= n || h >= heads) return;

  const int tiles = (n + 63) / 64;
  const uint32_t fullM = (tiles >= 32) ? 0xffffffffu : ((1u << tiles) - 1u);
  const uint32_t* itemMaskG = spBuf + 16;

  const bool qPacked = (qLayout & 2) != 0;
  const bool qPre    = (qLayout & 4) != 0;
  const bool kSpec   = (qLayout & 8) != 0;
  const bool q8_16   = (qLayout & 16) != 0;
  const bool qCompact = (qLayout & 64) != 0;
  const bool qIsE4M3 = (is8 != 0) || q8_16;
  const float effScale = (is8 || q8_16 || qPre) ? 1.0f : qkScaleLog2;

  const size_t qPosStride = qIsE4M3
      ? (qPacked ? 32u : (qCompact ? 128u : 1024u))
      : (qPacked ? 64u : (qCompact ? 256u : 1024u));
  const uint8_t* qRowBase = qPacked
      ? (qU8 + ((size_t)h * (size_t)n + (size_t)row) * (size_t)n * qPosStride)
      : (qU8 + (size_t)row * (size_t)n * qPosStride + (size_t)h * (qIsE4M3 ? 32u : 64u));

  const half* k16Qkvg = (!is8 && !kSpec)
      ? (reinterpret_cast<const half*>(kU8) + (size_t)row * (size_t)n * 512u + 128u + (size_t)h * 32u)
      : nullptr;

  unsigned long long wCount = 0, wGt30 = 0, wGt50 = 0, wGt90 = 0;
  unsigned long long wSumEps = 0, wSumKeep = 0;
  float wMaxEps = 0.0f;

  for (int qi = warp; qi < n; qi += 8) {
    // Load Q[row, qi, h, lane]
    float qv = 0.0f;
    if (qIsE4M3) {
      qv = decodeE4M3(qRowBase[(size_t)qi * qPosStride + (size_t)lane]);
    } else {
      const half* qp = reinterpret_cast<const half*>(qRowBase + (size_t)qi * qPosStride);
      qv = __half2float(qp[lane]);
    }
    qv *= effScale;

    const uint32_t m = itemMaskG[(rg * heads + h) * 32 + (qi >> 6)] & fullM;
    float mx = -1e30f;
    float lFull = 0.0f;
    float lKept = 0.0f;

    for (int k = 0; k < n; ++k) {
      float kv = 0.0f;
      if (is8 && kSpec) {
        const int kt = k >> 6, ks = k & 63;
        const uint8_t* sb = kU8 + (((size_t)h * (size_t)kvRg4 + (size_t)rg) * (size_t)kT + (size_t)kt) * 16384u;
        const int dSwz = lane ^ (((ks >> 2) & 1) << 4);
        kv = decodeE4M3(sb[r4 * 2048 + ks * 32 + dSwz]);
      } else if (!is8 && kSpec) {
        const int kt = k >> 6, ks = k & 63;
        const half* kb = reinterpret_cast<const half*>(
            kU8 + (((size_t)(rg * 4 + h) * (size_t)kT + (size_t)kt) * 8u + (size_t)(r4 * 2)) * 4096u);
        kv = __half2float(kb[ks * 32 + lane]);
      } else if (!is8) {
        kv = __half2float(k16Qkvg[(size_t)k * 512u + (size_t)lane]);
      }
      const float dot = warpSum32(qv * kv);
      if (lane == 0) {
        float bv = 0.0f;
        if (rawBias) {
          const size_t bIdx = biasT
              ? (((size_t)h * (size_t)biasD1 + (size_t)k) * (size_t)biasD0 + (size_t)qi)
              : (((size_t)h * (size_t)biasD1 + (size_t)qi) * (size_t)biasD0 + (size_t)k);
          bv = __half2float(rawBias[bIdx]);
        }
        if (isfinite(bv)) {
          const float s = dot + bv;
          if (s > mx) {
            const float sc = (mx > -1e20f) ? exp2f(mx - s) : 0.0f;
            lFull *= sc;
            lKept *= sc;
            mx = s;
          }
          const float w = exp2f(s - mx);
          lFull += w;
          if ((m >> (k >> 6)) & 1u) lKept += w;
        }
      }
    }
    if (lane == 0 && lFull > 0.0f && isfinite(lFull)) {
      float eps = 1.0f - (lKept / lFull);
      if (eps < 0.0f) eps = 0.0f;
      if (eps > 1.0f) eps = 1.0f;
      const float keepFrac = (float)__popc(m) / (float)tiles;
      ++wCount;
      wSumEps += (unsigned long long)(eps * 1e9f + 0.5f);
      wSumKeep += (unsigned long long)(keepFrac * 1e9f + 0.5f);
      if (eps > 0.30f) ++wGt30;
      if (eps > 0.50f) ++wGt50;
      if (eps > 0.90f) ++wGt90;
      if (eps > wMaxEps) wMaxEps = eps;
      int bin = (int)(eps * 100.0f);
      if (bin < 0) bin = 0;
      if (bin > 100) bin = 100;
      atomicAdd(&outBkt->hist[bin], 1ull);
    }
  }

  if (lane == 0 && wCount > 0) {
    atomicAdd(&outBkt->count, wCount);
    atomicAdd(&outBkt->sumEpsFixed, wSumEps);
    atomicAdd(&outBkt->sumKeepFixed, wSumKeep);
    atomicAdd(&outBkt->gt30, wGt30);
    atomicAdd(&outBkt->gt50, wGt50);
    atomicAdd(&outBkt->gt90, wGt90);
    atomicMax(&outBkt->maxEpsBits, __float_as_uint(wMaxEps));
    if (r4 == 0) {
      atomicAdd(&outBkt->countR0, wCount);
      atomicAdd(&outBkt->sumEpsR0Fixed, wSumEps);
    } else {
      atomicAdd(&outBkt->countR123, wCount);
      atomicAdd(&outBkt->sumEpsR123Fixed, wSumEps);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3a: Rank #5 — Per-head cross-entity peakedness kappa = max - mean
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) steerHeadPeakednessK(
    const half* __restrict__ bias,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    int heads, int n, int stride, int biasIsTrans,
    int modePl, int ppMinSep, int ppXor, int ppApplyGlobalTemp, int hasPpResB,
    float headCap, float* __restrict__ outScale, float* __restrict__ outKappa) {
  const int h = (int)blockIdx.x;
  if (h >= heads) return;
  const int tid = (int)threadIdx.x;
  const size_t total = (size_t)n * (size_t)n;
  const size_t baseH = (size_t)h * (size_t)n * (size_t)stride;

  float mx = -1e30f;
  float sum = 0.0f;
  int cnt = 0;

  for (size_t idx = (size_t)tid; idx < total; idx += (size_t)blockDim.x) {
    const int c = (int)(idx % (size_t)n);
    const int r = (int)(idx / (size_t)n);
    const int qi = biasIsTrans ? c : r;
    const int kj = biasIsTrans ? r : c;
    const uint8_t ri = role[qi];
    const uint8_t rj = role[kj];
    const bool iAnyLig = (ri & 16u) != 0u;
    const bool jAnyLig = (rj & 16u) != 0u;
    bool hit = false;
    if (modePl) {
      if (iAnyLig != jAnyLig) {
        const bool iLig = ((ri & 3u) == 2u);
        const bool jLig = ((rj & 3u) == 2u);
        hit = (iLig || jLig);
      }
    } else if (!iAnyLig && !jAnyLig) {
      const int sep = resPos[qi] - resPos[kj];
      if ((sep < 0 ? -sep : sep) >= ppMinSep) {
        const bool iPp = (ri & 4u) != 0u;
        const bool jPp = (rj & 4u) != 0u;
        const bool hitXor = ppXor ? (iPp != jPp) : (iPp || jPp);
        const bool hitPpRes = hasPpResB
            ? ((iPp && ((rj & 8u) != 0u)) || (jPp && ((ri & 8u) != 0u)))
            : hitXor;
        hit = hasPpResB
            ? (ppApplyGlobalTemp == 2 || (ppApplyGlobalTemp == 1 ? hitXor : hitPpRes))
            : (ppApplyGlobalTemp != 0 || hitPpRes);
      }
    }
    if (hit) {
      const float v = __half2float(bias[baseH + (size_t)r * (size_t)stride + (size_t)c]);
      if (isfinite(v) && v > -8.0f) {
        if (v > mx) mx = v;
        sum += v;
        ++cnt;
      }
    }
  }

  __shared__ float sMax[8];
  __shared__ float sSum[8];
  __shared__ int sCnt[8];
  const int warp = tid >> 5, lane = tid & 31;
  mx = warpMax32(mx);
  sum = warpSum32(sum);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
  if (lane == 0) { sMax[warp] = mx; sSum[warp] = sum; sCnt[warp] = cnt; }
  __syncthreads();
  if (tid == 0) {
    float totMax = -1e30f, totSum = 0.0f;
    int totCnt = 0;
    for (int w = 0; w < 8; ++w) {
      if (sCnt[w] > 0) {
        if (sMax[w] > totMax) totMax = sMax[w];
        totSum += sSum[w];
        totCnt += sCnt[w];
      }
    }
    float kappa = 0.0f;
    if (totCnt > 0) kappa = totMax - (totSum / (float)totCnt);
    outScale[h] = 1.0f;
    if (outKappa) outKappa[h] = kappa;
  }
}

// Kernel 3a2: v2-Final Bug C3 fix — leave bottom 12/16 heads at 1.0f, clamp ONLY top 4/16 sharpest heads
__global__ void __launch_bounds__(32) steerRankHeadScaleK(
    const float* __restrict__ kappa,
    float* __restrict__ outScale,
    int heads, float headCap, float minInvTemp) {
  if (threadIdx.x != 0 || heads <= 0) return;
  const int kTop = (heads >= 4) ? (heads / 4) : 1;
  for (int h = 0; h < heads; ++h) {
    const float kh = kappa[h];
    int higher = 0;
    for (int o = 0; o < heads; ++o) {
      if (kappa[o] > kh || (kappa[o] == kh && o < h)) ++higher;
    }
    if (higher < kTop && kh > headCap && kh > 1e-5f) {
      outScale[h] = fmaxf(minInvTemp, headCap / kh);
    } else {
      outScale[h] = 1.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Trunk Pairformer TriAttn bias steering (PL + opt-in long-range PP)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) steerTrunkBiasK(
    half* __restrict__ bias,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    const int* __restrict__ dPassIdx,
    const int* __restrict__ dHasPpResB,
    const float* __restrict__ headScale,
    const uint8_t* __restrict__ intraGuard,
    int heads, int n, int stride, int biasIsTrans, int maxPass,
    int plActive, float repelLog2, float attractLog2, float invTemp,
    float dropProb, float dropPenLog2, int patchSize,
    int llActive, float llInvTemp, float llRepelLog2,
    int ppActive, float ppInvTemp, float ppRepelLog2,
    int ppMinSep, int ppXor, int ppApplyGlobalTemp, int ppSameChainOnly,
    const int* __restrict__ compId, int hasCompSpec, float ppDropProb, float ppDropPenLog2, int ppDropPerBlock,
    uint32_t seedHash, uint32_t blockHash,
    const half* __restrict__ dPairBias2D, float bias2dScale, int bias2dPassLo, int bias2dPassHi,
    const int* __restrict__ dBias2dPassHi) {
  const int curPass = dPassIdx ? (*dPassIdx) : 0;
  const bool baseActive = (maxPass < 0) || (curPass <= maxPass);
  const int effBias2dPassHi = dBias2dPassHi ? (*dBias2dPassHi) : bias2dPassHi;
  const bool b2dActive = (dPairBias2D != nullptr) && (curPass >= bias2dPassLo) && (curPass <= effBias2dPassHi);
  if (!baseActive && !b2dActive) return;
  const size_t total = (size_t)heads * (size_t)n * (size_t)n;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int hasPpResB = dHasPpResB ? (*dHasPpResB) : 0;

  const int c = (int)(idx % (size_t)n);
  const size_t tmp = idx / (size_t)n;
  const int r = (int)(tmp % (size_t)n);
  const int h = (int)(tmp / (size_t)n);

  const int qi = biasIsTrans ? c : r;
  const int kj = biasIsTrans ? r : c;

  if (baseActive) do {
    const uint8_t ri = role[qi];
    const uint8_t rj = role[kj];
    const uint8_t riBase = ri & 3u;
    const uint8_t rjBase = rj & 3u;

    const bool iAnyLig = (ri & 16u) != 0u;
    const bool jAnyLig = (rj & 16u) != 0u;
    const bool iLig = (riBase == 2u);
    const bool jLig = (rjBase == 2u);

    if (iAnyLig != jAnyLig) {
      if (!plActive || (!iLig && !jLig)) break;
      const size_t off = ((size_t)h * (size_t)n + (size_t)r) * (size_t)stride + (size_t)c;
      float v = __half2float(bias[off]);
      if (!isfinite(v)) break;

      const float effInvTemp = headScale ? headScale[h] : invTemp;
      if (effInvTemp != 1.0f) v *= effInvTemp;

      const uint8_t protRole = iLig ? rjBase : riBase;
      if (protRole == 1u && repelLog2 != 0.0f) v -= repelLog2;
      else if (protRole == 3u && attractLog2 != 0.0f) v += attractLog2;

      if (dropProb > 0.0f) {
        const int protTok = iLig ? kj : qi;
        const int patch = protTok / patchSize;
        const uint32_t passU = (uint32_t)curPass;
        const uint32_t hh = mix32(seedHash ^ (passU * 0x9e3779b1u) ^ blockHash ^
                                  ((uint32_t)h * 0x85ebca6bu) ^ ((uint32_t)patch * 0xc2b2ae35u));
        const float u = (float)(hh >> 8) * (1.0f / 16777216.0f);
        if (u < dropProb) v -= dropPenLog2;
      }

      if (v < -kClampBiasLog2) v = -kClampBiasLog2;
      if (v >  kClampBiasLog2) v =  kClampBiasLog2;
      bias[off] = __float2half(v);
      break;
    }

    if (iAnyLig) {
      if (!llActive || (!iLig && !jLig)) break;
      if ((resPos[qi] >> 16) == (resPos[kj] >> 16)) break;
      const size_t off = ((size_t)h * (size_t)n + (size_t)r) * (size_t)stride + (size_t)c;
      float v = __half2float(bias[off]);
      if (!isfinite(v)) break;
      if (llInvTemp != 1.0f) v *= llInvTemp;
      if (llRepelLog2 != 0.0f) v -= llRepelLog2;
      if (v < -kClampBiasLog2) v = -kClampBiasLog2;
      if (v >  kClampBiasLog2) v =  kClampBiasLog2;
      bias[off] = __float2half(v);
      break;
    }

    if (ppActive) {
      const bool sameChain = ((resPos[qi] >> 16) == (resPos[kj] >> 16));
      const bool sameComp = compId ? (compId[qi] == compId[kj]) : sameChain;
      if (hasCompSpec && sameComp) break; // 100% rigid-subunit protection (VH-VL, Ag1-Ag2, etc.)!
      if (ppSameChainOnly && !sameChain) break;
      const int sep = resPos[qi] - resPos[kj];
      const int absSep = sep < 0 ? -sep : sep;
      if (sameChain && absSep < ppMinSep) break; // keep 100% of local secondary-structure contacts untouched!
      if (sameChain) {
        if (intraGuard && intraGuard[(size_t)qi * (size_t)n + (size_t)kj] != 0u) break;
        if (!intraGuard && ppMinSep >= 32 && absSep < 64 && ppApplyGlobalTemp != 0 && !hasPpResB) break;
      }

      const bool iPp = (ri & 4u) != 0u;
      const bool jPp = (rj & 4u) != 0u;
      const bool isAbI = (ri & (4u | 32u)) != 0u;
      const bool isAbJ = (rj & (4u | 32u)) != 0u;
      const bool isInertI = (ri & 32u) != 0u;
      const bool isInertJ = (rj & 32u) != 0u;
      const bool isAgI = ((ri & 16u) == 0u) && !isAbI;
      const bool isAgJ = ((rj & 16u) == 0u) && !isAbJ;
      if (isAbI && isAbJ && (isInertI || isInertJ)) break;
      const bool hitInert = !sameChain && ((isInertI && isAgJ) || (isInertJ && isAgI));
      const bool hitXor = ppXor ? (iPp != jPp) : (iPp || jPp);
      const bool hitPpRes = hasPpResB
          ? ((iPp && ((rj & 8u) != 0u)) || (jPp && ((ri & 8u) != 0u)))
          : hitXor;
      const float effPpInvTemp = (!plActive && headScale) ? headScale[h] : ppInvTemp;
      const bool doTemp = !hitInert && !(isAbI && isAbJ) && (effPpInvTemp != 1.0f) && (hasPpResB
          ? (ppApplyGlobalTemp == 2 || (ppApplyGlobalTemp == 1 ? hitXor : hitPpRes))
          : (ppApplyGlobalTemp != 0 || hitPpRes));
      const bool doRepel = ((ppRepelLog2 != 0.0f) && hitPpRes) || hitInert;
      const bool doDrop = (ppDropProb > 0.0f) && !sameComp;
      const bool doAttract = !sameComp && (attractLog2 != 0.0f) && ((iPp && rjBase == 3u) || (jPp && riBase == 3u));
      if (!doTemp && !doRepel && !doDrop && !doAttract) break;

      const size_t off = ((size_t)h * (size_t)n + (size_t)r) * (size_t)stride + (size_t)c;
      float v = __half2float(bias[off]);
      if (!isfinite(v)) break;
      if (doTemp) v *= effPpInvTemp;
      if (doRepel) v -= (hitInert ? (ppRepelLog2 > 0.0f ? ppRepelLog2 : 16.0f * kLog2E) : ppRepelLog2);
      if (doAttract) v += attractLog2;
      if (doDrop) {
        const int pQ = qi / patchSize;
        const int pK = kj / patchSize;
        const int pLo = pQ < pK ? pQ : pK;
        const int pHi = pQ < pK ? pK : pQ;
        const uint32_t passU = (uint32_t)curPass;
        const uint32_t blkMix = ppDropPerBlock ? (blockHash ^ ((uint32_t)h * 0x85ebca6bu)) : 0u;
        const uint32_t hh = mix32(seedHash ^ (passU * 0x9e3779b1u) ^ blkMix ^
                                  ((uint32_t)pLo * 0xc2b2ae35u) ^ ((uint32_t)pHi * 0x27d4eb2du));
        const float u = (float)(hh >> 8) * (1.0f / 16777216.0f);
        if (u < ppDropProb) v -= ppDropPenLog2;
      }
      if (v < -kClampBiasLog2) v = -kClampBiasLog2;
      if (v >  kClampBiasLog2) v =  kClampBiasLog2;
      bias[off] = __float2half(v);
    }
  } while (0);

  // Tier-2 Direct 2D Pair-Attention Bias (bypasses ppMinSep=32/sameChain so cryptic lids work; hard-guards |qi-kj|<=4)
  if (b2dActive) {
    const int tokSep = qi - kj;
    const int absTokSep = tokSep < 0 ? -tokSep : tokSep;
    if (absTokSep > 4) {
      float b2d = __half2float(dPairBias2D[(size_t)qi * (size_t)n + (size_t)kj]) * bias2dScale;
      if (isfinite(b2d) && fabsf(b2d) > 1e-4f) {
        b2d = fminf(fmaxf(b2d, -16.0f), 6.0f);
        const size_t off = ((size_t)h * (size_t)n + (size_t)r) * (size_t)stride + (size_t)c;
        float v = __half2float(bias[off]);
        if (isfinite(v)) {
          v += b2d * kLog2E;
          if (v < -kClampBiasLog2) v = -kClampBiasLog2;
          if (v >  kClampBiasLog2) v =  kClampBiasLog2;
          bias[off] = __float2half(v);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4a: ToMA-Inverse crossChainMax24K Focal-Anchor Scorer (PL + cross-chain PP)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t floatToOrderedUint(float f) {
  uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static float orderedUintToFloat(uint32_t u) {
  u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
  float f = 0.0f;
  memcpy(&f, &u, sizeof(float));
  return f;
}

static uint32_t floatToOrderedUintHost(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, sizeof(float));
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(256) steerScoreProtResiduesK(
    half* __restrict__ bh,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    uint32_t* __restrict__ outScoresU32,
    int heads, int n, int stride, int modePp, int ppXor, int hasPpRes) {
  const int prot = (int)blockIdx.x;
  if (prot >= n || (role[prot] & 16u) != 0u) return;
  const int tid = (int)threadIdx.x;
  const int protChain = resPos[prot] >> 16;
  const bool protPp = (role[prot] & 4u) != 0u;
  float mx = -1e30f;
  for (int h = 0; h < heads; ++h) {
    const size_t baseH = (size_t)h * (size_t)n * (size_t)stride;
    for (int j = tid; j < n; j += blockDim.x) {
      bool partner = false;
      if (!modePp) {
        partner = ((role[j] & 3u) == 2u);
      } else if ((role[j] & 16u) == 0u && (resPos[j] >> 16) != protChain) {
        if (!hasPpRes) partner = true;
        else partner = ppXor ? (protPp != ((role[j] & 4u) != 0u)) : (protPp || ((role[j] & 4u) != 0u));
      }
      if (partner) {
        const float v1 = __half2float(bh[baseH + (size_t)prot * (size_t)stride + (size_t)j]);
        const float v2 = __half2float(bh[baseH + (size_t)j * (size_t)stride + (size_t)prot]);
        if (isfinite(v1) && v1 > mx) mx = v1;
        if (isfinite(v2) && v2 > mx) mx = v2;
      }
    }
  }
  __shared__ float sMax[8];
  const int warp = tid >> 5, lane = tid & 31;
  mx = warpMax32(mx);
  if (lane == 0) sMax[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float totM = -1e30f;
    for (int w = 0; w < 8; ++w) if (sMax[w] > totM) totM = sMax[w];
    if (totM > -1e29f) atomicMax(&outScoresU32[prot], floatToOrderedUint(totM));
  }
}

// Kernel 4a2: 2-Tier sigma midpoint blend 0.5*(steered + clean)
__global__ void __launch_bounds__(256) steerBlendHalfK(
    half* __restrict__ cur,
    const half* __restrict__ clean,
    size_t count, float alphaClean) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float vc = __half2float(cur[idx]);
  const float vn = __half2float(clean[idx]);
  if (isfinite(vc) && isfinite(vn)) {
    cur[idx] = __float2half((1.0f - alphaClean) * vc + alphaClean * vn);
  }
}

// ---------------------------------------------------------------------------
// Kernel 4b: Diffusion TCACHE.biasHalf bias steering (PL + opt-in long-range PP)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) steerDiffBiasK(
    half* __restrict__ bh,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    const uint8_t* __restrict__ autoMask,
    const float* __restrict__ headScale,
    const uint8_t* __restrict__ intraGuard,
    int heads, int n, int stride, int blockIdxDiff,
    int plActive, float repelLog2, float attractLog2, float invTemp,
    float dropProb, float dropPenLog2, int dropPerBlock, int patchSize,
    int topCapMode, float topCapValLog2, float ppTopCapValLog2, float topPenLog2,
    int llActive, float llInvTemp, float llRepelLog2,
    int ppActive, float ppInvTemp, float ppRepelLog2,
    int ppMinSep, int ppXor, int ppApplyGlobalTemp, int hasPpRes, int hasPpResB, int ppSameChainOnly,
    const int* __restrict__ compId, int hasCompSpec,
    uint32_t seedHash,
    const half* __restrict__ dPairBias2D, float bias2dScale) {
  const size_t total = (size_t)heads * (size_t)n * (size_t)n;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int j = (int)(idx % (size_t)n);
  const size_t tmp = idx / (size_t)n;
  const int i = (int)(tmp % (size_t)n);
  const int h = (int)(tmp / (size_t)n);

  do {
    const uint8_t ri = role[i];
    const uint8_t rj = role[j];
    const uint8_t riBase = ri & 3u;
    const uint8_t rjBase = rj & 3u;
    const bool iAnyLig = (ri & 16u) != 0u;
    const bool jAnyLig = (rj & 16u) != 0u;
    const bool iLig = (riBase == 2u);
    const bool jLig = (rjBase == 2u);

    if (iAnyLig != jAnyLig) {
      if (!plActive || (!iLig && !jLig)) break;
      const size_t off = ((size_t)h * (size_t)n + (size_t)i) * (size_t)stride + (size_t)j;
      float v = __half2float(bh[off]);
      if (!isfinite(v)) break;

      const float effInvTemp = headScale ? headScale[h] : invTemp;
      if (effInvTemp != 1.0f) v *= effInvTemp;

      const int protTok = iLig ? j : i;
      const uint8_t protRole = iLig ? rjBase : riBase;

      if (protRole == 1u && repelLog2 != 0.0f) v -= repelLog2;
      else if (protRole == 3u && attractLog2 != 0.0f) v += attractLog2;

      if (autoMask && (autoMask[protTok] & 1u) != 0u) {
        if (topCapMode) {
          if (v > topCapValLog2) v = topCapValLog2;
        } else {
          v -= topPenLog2;
        }
      }

      if (dropProb > 0.0f) {
        const int patch = protTok / patchSize;
        uint32_t salt = (uint32_t)patch * 0xc2b2ae35u;
        if (dropPerBlock) salt ^= ((uint32_t)blockIdxDiff * 0x27d4eb2du) ^ ((uint32_t)h * 0x165667b1u);
        const uint32_t hh = mix32(seedHash ^ salt);
        const float u = (float)(hh >> 8) * (1.0f / 16777216.0f);
        if (u < dropProb) v -= dropPenLog2;
      }

      if (v < -kClampBiasLog2) v = -kClampBiasLog2;
      if (v >  kClampBiasLog2) v =  kClampBiasLog2;
      bh[off] = __float2half(v);
      break;
    }

    if (iAnyLig) {
      if (!llActive || (!iLig && !jLig)) break;
      if ((resPos[i] >> 16) == (resPos[j] >> 16)) break;
      const size_t off = ((size_t)h * (size_t)n + (size_t)i) * (size_t)stride + (size_t)j;
      float v = __half2float(bh[off]);
      if (!isfinite(v)) break;
      if (llInvTemp != 1.0f) v *= llInvTemp;
      if (llRepelLog2 != 0.0f) v -= llRepelLog2;
      if (v < -kClampBiasLog2) v = -kClampBiasLog2;
      if (v >  kClampBiasLog2) v =  kClampBiasLog2;
      bh[off] = __float2half(v);
      break;
    }

    if (ppActive) {
      const bool sameChain = ((resPos[i] >> 16) == (resPos[j] >> 16));
      const bool sameComp = compId ? (compId[i] == compId[j]) : sameChain;
      if (hasCompSpec && sameComp) break;
      if (ppSameChainOnly && !sameChain) break;
      const int sep = resPos[i] - resPos[j];
      const int absSep = sep < 0 ? -sep : sep;
      if (absSep < ppMinSep) break; // keep 100% of local secondary-structure contacts untouched!
      if (sameChain) {
        if (intraGuard && intraGuard[(size_t)i * (size_t)n + (size_t)j] != 0u) break;
        if (!intraGuard && ppMinSep >= 32 && absSep < 64 && ppApplyGlobalTemp != 0 && !hasPpResB) break;
      }

      const bool iPp = (ri & 4u) != 0u;
      const bool jPp = (rj & 4u) != 0u;
      const bool isAbI = (ri & (4u | 32u)) != 0u;
      const bool isAbJ = (rj & (4u | 32u)) != 0u;
      const bool isInertI = (ri & 32u) != 0u;
      const bool isInertJ = (rj & 32u) != 0u;
      const bool isAgI = ((ri & 16u) == 0u) && !isAbI;
      const bool isAgJ = ((rj & 16u) == 0u) && !isAbJ;
      if (isAbI && isAbJ && (isInertI || isInertJ)) break;
      const bool hitInert = !sameChain && ((isInertI && isAgJ) || (isInertJ && isAgI));
      const bool hitXor = ppXor ? (iPp != jPp) : (iPp || jPp);
      const bool hitPpRes = hasPpResB
          ? ((iPp && ((rj & 8u) != 0u)) || (jPp && ((ri & 8u) != 0u)))
          : hitXor;
      const float effPpInvTemp = (!plActive && headScale) ? headScale[h] : ppInvTemp;
      const bool doTemp = !hitInert && !(isAbI && isAbJ) && (effPpInvTemp != 1.0f) && (hasPpResB
          ? (ppApplyGlobalTemp == 2 || (ppApplyGlobalTemp == 1 ? hitXor : hitPpRes))
          : (ppApplyGlobalTemp != 0 || hitPpRes));
      const bool doRepel = ((ppRepelLog2 != 0.0f) && hitPpRes) || hitInert;
      const bool doPpTop = (!sameChain && !(isAbI && isAbJ) && (!hasPpRes || hitXor) && autoMask && (((autoMask[i] & 2u) != 0u) || ((autoMask[j] & 2u) != 0u)));
      const bool doAttract = !sameComp && (attractLog2 != 0.0f) && ((iPp && rjBase == 3u) || (jPp && riBase == 3u));
      if (!doTemp && !doRepel && !doPpTop && !doAttract) break;

      const size_t off = ((size_t)h * (size_t)n + (size_t)i) * (size_t)stride + (size_t)j;
      float v = __half2float(bh[off]);
      if (!isfinite(v)) break;
      if (doTemp) v *= effPpInvTemp;
      if (doRepel) v -= (hitInert ? (ppRepelLog2 > 0.0f ? ppRepelLog2 : 16.0f * kLog2E) : ppRepelLog2);
      if (doAttract) v += attractLog2;
      if (doPpTop) {
        if (topCapMode) {
          if (v > ppTopCapValLog2) v = ppTopCapValLog2;
        } else {
          v -= topPenLog2;
        }
      }
      if (v < -kClampBiasLog2) v = -kClampBiasLog2;
      if (v >  kClampBiasLog2) v =  kClampBiasLog2;
      bh[off] = __float2half(v);
    }
  } while (0);

  if (dPairBias2D != nullptr) {
    const int tokSep = i - j;
    const int absTokSep = tokSep < 0 ? -tokSep : tokSep;
    if (absTokSep > 4) {
      float b2d = __half2float(dPairBias2D[(size_t)i * (size_t)n + (size_t)j]) * bias2dScale;
      if (isfinite(b2d) && fabsf(b2d) > 1e-4f) {
        b2d = fminf(fmaxf(b2d, -16.0f), 6.0f);
        const size_t off = ((size_t)h * (size_t)n + (size_t)i) * (size_t)stride + (size_t)j;
        float v = __half2float(bh[off]);
        if (isfinite(v)) {
          v += b2d * kLog2E;
          if (v < -kClampBiasLog2) v = -kClampBiasLog2;
          if (v >  kClampBiasLog2) v =  kClampBiasLog2;
          bh[off] = __float2half(v);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 5: Rank #4A — Synchronized AtomEncoder/AtomDecoder enc.tp steering
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) steerAtomTpK(
    float* __restrict__ tp,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    const uint8_t* __restrict__ intraGuard,
    int n, int Cp,
    int plActive, float invTemp, int hasMaskRepel,
    int llActive, float llInvTemp, int hasLlRepel,
    int ppActive, float ppInvTemp, int hasPpRepel,
    int ppMinSep, int ppXor, int ppApplyGlobalTemp, int hasPpResB, int ppSameChainOnly) {
  const size_t total = (size_t)n * (size_t)n * (size_t)Cp;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const size_t ij = idx / (size_t)Cp;
  const int i = (int)(ij / (size_t)n);
  const int j = (int)(ij % (size_t)n);

  const uint8_t ri = role[i];
  const uint8_t rj = role[j];
  const uint8_t riBase = ri & 3u;
  const uint8_t rjBase = rj & 3u;
  const bool iAnyLig = (ri & 16u) != 0u;
  const bool jAnyLig = (rj & 16u) != 0u;
  const bool iLig = (riBase == 2u);
  const bool jLig = (rjBase == 2u);

  if (iAnyLig != jAnyLig) {
    if (!plActive || (!iLig && !jLig)) return;
    const uint8_t protRole = iLig ? rjBase : riBase;
    if (hasMaskRepel && protRole == 1u) {
      tp[idx] = 0.0f;
    } else if (invTemp != 1.0f) {
      tp[idx] *= invTemp;
    }
    return;
  }

  if (iAnyLig) {
    if (!llActive || (!iLig && !jLig)) return;
    if ((resPos[i] >> 16) == (resPos[j] >> 16)) return;
    if (hasLlRepel) tp[idx] = 0.0f;
    else if (llInvTemp != 1.0f) tp[idx] *= llInvTemp;
    return;
  }

  if (ppActive) {
    const bool sameChain = ((resPos[i] >> 16) == (resPos[j] >> 16));
    if (ppSameChainOnly && !sameChain) return;
    const int sep = resPos[i] - resPos[j];
    const int absSep = sep < 0 ? -sep : sep;
    if (absSep < ppMinSep) return;
    if (sameChain) {
      if (intraGuard && intraGuard[(size_t)i * (size_t)n + (size_t)j] != 0u) return;
      if (!intraGuard && ppMinSep >= 32 && absSep < 64 && ppApplyGlobalTemp != 0 && !hasPpResB) return;
    }
    const bool iPp = (ri & 4u) != 0u;
    const bool jPp = (rj & 4u) != 0u;
    const bool hitXor = ppXor ? (iPp != jPp) : (iPp || jPp);
    const bool hitPpRes = hasPpResB
        ? ((iPp && ((rj & 8u) != 0u)) || (jPp && ((ri & 8u) != 0u)))
        : hitXor;
    const bool doRepel = hasPpRepel && hitPpRes;
    const bool doTemp = (ppInvTemp != 1.0f) && (hasPpResB
        ? (ppApplyGlobalTemp == 2 || (ppApplyGlobalTemp == 1 ? hitXor : hitPpRes))
        : (ppApplyGlobalTemp != 0 || hitPpRes));
    if (doRepel) tp[idx] = 0.0f;
    else if (doTemp) tp[idx] *= ppInvTemp;
  }
}

// ---------------------------------------------------------------------------
// Kernel 6: Rank #1B — Analytical Chirality Projection (matches atom.cuh improperDihedralB)
// ---------------------------------------------------------------------------
static double improperDihedralHost(const double* b0, const double* b1, const double* b2) {
  const double eps = 1e-6;
  const double length = std::sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]) + eps;
  const double invLen = 1.0 / length;
  const double n[3] = {b1[0] * invLen, b1[1] * invLen, b1[2] * invLen};
  const double pb0 = b0[0] * n[0] + b0[1] * n[1] + b0[2] * n[2];
  const double pb2 = b2[0] * n[0] + b2[1] * n[1] + b2[2] * n[2];
  double v[3], w[3];
  for (int k = 0; k < 3; ++k) { v[k] = b0[k] - pb0 * n[k]; w[k] = b2[k] - pb2 * n[k]; }
  const double cr[3] = {n[1] * v[2] - n[2] * v[1], n[2] * v[0] - n[0] * v[2], n[0] * v[1] - n[1] * v[0]};
  return std::atan2(cr[0] * w[0] + cr[1] * w[1] + cr[2] * w[2] + eps,
                    v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + eps);
}

static float covRadiusA(int elem) {
  switch (elem) {
    case 1: return 0.31f;
    case 5: return 0.84f;
    case 6: return 0.76f;
    case 7: return 0.71f;
    case 8: return 0.66f;
    case 9: return 0.57f;
    case 14: return 1.11f;
    case 15: return 1.07f;
    case 16: return 1.05f;
    case 17: return 1.02f;
    case 35: return 1.20f;
    case 53: return 1.39f;
    default: return 0.80f;
  }
}

__device__ double improperDihedralDev(const double* b0, const double* b1, const double* b2) {
  const double eps = 1e-6;
  const double length = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]) + eps;
  const double invLen = 1.0 / length;
  const double n[3] = {b1[0] * invLen, b1[1] * invLen, b1[2] * invLen};
  const double pb0 = b0[0] * n[0] + b0[1] * n[1] + b0[2] * n[2];
  const double pb2 = b2[0] * n[0] + b2[1] * n[1] + b2[2] * n[2];
  double v[3], w[3];
  for (int k = 0; k < 3; ++k) { v[k] = b0[k] - pb0 * n[k]; w[k] = b2[k] - pb2 * n[k]; }
  const double cr[3] = {n[1] * v[2] - n[2] * v[1], n[2] * v[0] - n[0] * v[2], n[0] * v[1] - n[1] * v[0]};
  return atan2(cr[0] * w[0] + cr[1] * w[1] + cr[2] * w[2] + eps,
               v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + eps);
}

__global__ void __launch_bounds__(128) steerChiralProjK(
    const float* __restrict__ dIn,
    float* __restrict__ dOut,
    const int* __restrict__ centers,
    const float* __restrict__ angles,
    const int* __restrict__ offsets,
    const int* __restrict__ entries,
    const int* __restrict__ active,
    int activeCount, size_t atoms, int ns, float eta, float maxDisp) {
  const size_t group = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 2;
  const int a = (int)(threadIdx.x & 3);
  if (group >= (size_t)activeCount * (size_t)ns) return;
  const size_t k = group / (size_t)activeCount;
  const size_t atom = (size_t)active[group % (size_t)activeCount];
  const int e0 = offsets[atom], e1 = offsets[atom + 1];
  const float* x = dIn + k * atoms * 3;
  double g = 0.0;
  const double step = 1e-4, invStep = 1.0 / step;
  for (int e = e0; e < e1; ++e) {
    const int centre = entries[e] >> 2;
    const int corner = entries[e] & 3;
    const double ideal = (double)angles[centre];
    if (ideal == 0.0) continue;
    const int* c4 = centers + centre * 4;
    const double d0 = corner == 0 ? step : 0.0;
    const double d1 = corner == 1 ? step : 0.0;
    const double d2 = corner == 2 ? step : 0.0;
    const double d3 = corner == 3 ? step : 0.0;
    double b0[3], b1[3], b2[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const double q0 = (double)x[(size_t)c4[0] * 3 + j] + (a == j ? d0 : 0.0);
      const double q1 = (double)x[(size_t)c4[1] * 3 + j] + (a == j ? d1 : 0.0);
      const double q2 = (double)x[(size_t)c4[2] * 3 + j] + (a == j ? d2 : 0.0);
      const double q3 = (double)x[(size_t)c4[3] * 3 + j] + (a == j ? d3 : 0.0);
      b0[j] = q0 - q1; b1[j] = q2 - q1; b2[j] = q3 - q2;
    }
    const double val = improperDihedralDev(b0, b1, b2) - ideal;
    const double mid = __shfl_sync(0xffffffffu, val, 3, 4);
    if (a < 3) {
      const double err = remainder(mid, 6.283185307179586);
      const double derivative = 2.0 * err * remainder(val - mid, 6.283185307179586) * invStep;
      if (isfinite(derivative)) g += derivative;
    }
  }
  const float delta = (a < 3 && isfinite(g)) ? (float)(-eta * g) : 0.0f;
  const float dsq = delta * delta;
  const float n0 = __shfl_sync(0xffffffffu, dsq, 0, 4);
  const float n1 = __shfl_sync(0xffffffffu, dsq, 1, 4);
  const float n2 = __shfl_sync(0xffffffffu, dsq, 2, 4);
  const float norm = sqrtf(n0 + n1 + n2);
  const float sc = (norm > maxDisp && norm > 1e-6f) ? (maxDisp / norm) : 1.0f;
  if (a < 3) {
    dOut[(k * atoms + atom) * 3 + a] = x[atom * 3 + a] + delta * sc;
  }
}

// Kernel 6b: v2-Final Bug C2 fix — 1-warp analytical plane reflection at tHat crossing 4.0 A
__global__ void __launch_bounds__(32) steerChiralReflectK(
    float* __restrict__ dOut,
    const int* __restrict__ centers,
    const float* __restrict__ angles,
    const int* __restrict__ reflectCorner,
    int count, size_t atoms, int ns) {
  const int s = (int)blockIdx.x;
  if (s >= ns || threadIdx.x != 0) return;
  float* x = dOut + (size_t)s * atoms * 3u;
  for (int c = 0; c < count; ++c) {
    const double ideal = (double)angles[c];
    if (ideal == 0.0) continue;
    const int* c4 = centers + c * 4;
    double b0[3], b1[3], b2[3];
    for (int j = 0; j < 3; ++j) {
      const double q0 = (double)x[(size_t)c4[0] * 3u + j];
      const double q1 = (double)x[(size_t)c4[1] * 3u + j];
      const double q2 = (double)x[(size_t)c4[2] * 3u + j];
      const double q3 = (double)x[(size_t)c4[3] * 3u + j];
      b0[j] = q0 - q1; b1[j] = q2 - q1; b2[j] = q3 - q2;
    }
    const double val = improperDihedralDev(b0, b1, b2);
    const double err = remainder(val - ideal, 6.283185307179586);
    if (val * ideal < 0.0 && fabs(err) > 0.8) {
      const int rc = reflectCorner[c];
      if (rc < 0) continue;
      const int pAtom = c4[rc];
      int pl[3], np = 0;
      for (int k = 0; k < 4; ++k) if (k != rc) pl[np++] = c4[k];
      const float ax = x[(size_t)pl[0] * 3u + 0u], ay = x[(size_t)pl[0] * 3u + 1u], az = x[(size_t)pl[0] * 3u + 2u];
      const float ux = x[(size_t)pl[1] * 3u + 0u] - ax, uy = x[(size_t)pl[1] * 3u + 1u] - ay, uz = x[(size_t)pl[1] * 3u + 2u] - az;
      const float vx = x[(size_t)pl[2] * 3u + 0u] - ax, vy = x[(size_t)pl[2] * 3u + 1u] - ay, vz = x[(size_t)pl[2] * 3u + 2u] - az;
      const float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      const float n2 = nx * nx + ny * ny + nz * nz;
      if (n2 > 1e-8f) {
        const float px = x[(size_t)pAtom * 3u + 0u], py = x[(size_t)pAtom * 3u + 1u], pz = x[(size_t)pAtom * 3u + 2u];
        const float proj = 2.0f * ((px - ax) * nx + (py - ay) * ny + (pz - az) * nz) / n2;
        x[(size_t)pAtom * 3u + 0u] = px - proj * nx;
        x[(size_t)pAtom * 3u + 1u] = py - proj * ny;
        x[(size_t)pAtom * 3u + 2u] = pz - proj * nz;
      }
    }
  }
}

static void ensurePassIdxDev(cudaStream_t stream) {
  if (!g_st.dPassIdx) {
    cudaMalloc(&g_st.dPassIdx, sizeof(int));
    int zero = 0;
    cudaMemcpyAsync(g_st.dPassIdx, &zero, sizeof(int), cudaMemcpyHostToDevice, stream);
  }
  if (!g_st.dHasPpResB) {
    cudaMalloc(&g_st.dHasPpResB, sizeof(int));
    int zero = 0;
    cudaMemcpyAsync(g_st.dHasPpResB, &zero, sizeof(int), cudaMemcpyHostToDevice, stream);
  }
  if (!g_st.dBias2dPassHi) {
    cudaMalloc(&g_st.dBias2dPassHi, sizeof(int));
    int hi = cfg().bias2dPassHi;
    cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
  }
}

static void ensureHeadScaleDev(int count) {
  if (count > g_st.dHeadScaleCap) {
    if (g_st.dHeadScale) cudaFree(g_st.dHeadScale);
    if (g_st.dHeadKappa) cudaFree(g_st.dHeadKappa);
    cudaMalloc(&g_st.dHeadScale, (size_t)count * sizeof(float));
    cudaMalloc(&g_st.dHeadKappa, (size_t)count * sizeof(float));
    g_st.dHeadScaleCap = count;
  }
}

static void ensureAuditDev(cudaStream_t stream) {
  if (!g_st.dAudit) {
    cudaMalloc(&g_st.dAudit, sizeof(AuditDeviceBuf));
  }
  cudaMemsetAsync(g_st.dAudit, 0, sizeof(AuditDeviceBuf), stream);
}

// ---------------------------------------------------------------------------
// Wave 2 Helpers: Self-contained Kabsch rigid alignment + PDB/mmCIF parser
// ---------------------------------------------------------------------------
static void rigidAlignHost(float* x, const float* target, const float* w, int n) {
  double tot = 0, cx[3] = {0, 0, 0}, ct[3] = {0, 0, 0};
  for (int a = 0; a < n; ++a) {
    tot += w[a];
    for (int k = 0; k < 3; ++k) {
      cx[k] += w[a] * x[a * 3 + k];
      ct[k] += w[a] * target[a * 3 + k];
    }
  }
  tot = std::max(tot, 1e-8);
  for (int k = 0; k < 3; ++k) { cx[k] /= tot; ct[k] /= tot; }
  double h[9] = {0};
  for (int a = 0; a < n; ++a) {
    if (w[a] == 0.0f) continue;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        h[i * 3 + j] += w[a] * (target[a * 3 + i] - ct[i]) * (x[a * 3 + j] - cx[j]);
  }
  double m[9], v[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += h[k * 3 + i] * h[k * 3 + j];
      m[i * 3 + j] = s;
    }
  for (int sweep = 0; sweep < 32; ++sweep) {
    double off = m[1] * m[1] + m[2] * m[2] + m[5] * m[5];
    if (off <= 1e-30 * (m[0] * m[0] + m[4] * m[4] + m[8] * m[8])) break;
    const int P[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (auto& pq : P) {
      int p = pq[0], q = pq[1];
      double apq = m[p * 3 + q];
      if (std::fabs(apq) < 1e-300) continue;
      double theta = (m[q * 3 + q] - m[p * 3 + p]) / (2.0 * apq);
      double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
      double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
      for (int k = 0; k < 3; ++k) { double akp = m[k * 3 + p], akq = m[k * 3 + q]; m[k * 3 + p] = c * akp - s * akq; m[k * 3 + q] = s * akp + c * akq; }
      for (int k = 0; k < 3; ++k) { double apk = m[p * 3 + k], aqk = m[q * 3 + k]; m[p * 3 + k] = c * apk - s * aqk; m[q * 3 + k] = s * apk + c * aqk; }
      for (int k = 0; k < 3; ++k) { double vkp = v[k * 3 + p], vkq = v[k * 3 + q]; v[k * 3 + p] = c * vkp - s * vkq; v[k * 3 + q] = s * vkp + c * vkq; }
    }
  }
  double ev[3] = {m[0], m[4], m[8]};
  int order[3] = {0, 1, 2};
  std::sort(order, order + 3, [&](int a, int b) { return ev[a] > ev[b]; });
  double vv[9], uu[9] = {0};
  bool good[3] = {false, false, false};
  double floorVal = 1e-12 * std::fabs(ev[order[0]] ? ev[order[0]] : 1.0);
  for (int c = 0; c < 3; ++c) {
    for (int r = 0; r < 3; ++r) vv[r * 3 + c] = v[r * 3 + order[c]];
    double sig = std::sqrt(std::max(ev[order[c]], 0.0));
    if (ev[order[c]] <= floorVal) continue;
    for (int r = 0; r < 3; ++r) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += h[r * 3 + k] * vv[k * 3 + c];
      uu[r * 3 + c] = s / sig;
    }
    double len = std::sqrt(uu[c] * uu[c] + uu[3 + c] * uu[3 + c] + uu[6 + c] * uu[6 + c]);
    if (std::fabs(len - 1.0) > 1e-6) { uu[c] = uu[3 + c] = uu[6 + c] = 0; } else good[c] = true;
  }
  for (int c = 0; c < 3; ++c) {
    if (good[c]) continue;
    double best[3] = {0, 0, 0}, bestLen = -1;
    for (int sd = 0; sd < 3; ++sd) {
      double wv[3] = {0, 0, 0}; wv[sd] = 1;
      for (int k = 0; k < 3; ++k) if (good[k]) {
        double dot = wv[0] * uu[k] + wv[1] * uu[3 + k] + wv[2] * uu[6 + k];
        for (int r = 0; r < 3; ++r) wv[r] -= dot * uu[r * 3 + k];
      }
      double len = std::sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]);
      if (len > bestLen) { bestLen = len; for (int r = 0; r < 3; ++r) best[r] = wv[r]; }
    }
    for (int r = 0; r < 3; ++r) uu[r * 3 + c] = best[r] / std::max(bestLen, 1e-12);
    good[c] = true;
  }
  double uvt[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += uu[i * 3 + k] * vv[j * 3 + k];
      uvt[i * 3 + j] = s;
    }
  double det = uvt[0] * (uvt[4] * uvt[8] - uvt[5] * uvt[7])
             - uvt[1] * (uvt[3] * uvt[8] - uvt[5] * uvt[6])
             + uvt[2] * (uvt[3] * uvt[7] - uvt[4] * uvt[6]);
  double sign = det < 0 ? -1.0 : 1.0, r[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += uu[i * 3 + k] * (k == 2 ? sign : 1.0) * vv[j * 3 + k];
      r[i * 3 + j] = s;
    }
  for (int a = 0; a < n; ++a) {
    double d[3] = {x[a * 3] - cx[0], x[a * 3 + 1] - cx[1], x[a * 3 + 2] - cx[2]};
    for (int i = 0; i < 3; ++i)
      x[a * 3 + i] = (float)(d[0] * r[i * 3] + d[1] * r[i * 3 + 1] + d[2] * r[i * 3 + 2] + ct[i]);
  }
}

struct RefAtomRec {
  int asym;   // 1-based chain index ('A' -> 1, 'B' -> 2, ...)
  int resSeq;
  std::string atomName;
  bool isHet;
  float x, y, z;
};

static int chainStrToAsym(const std::string& cs) {
  if (cs.empty()) return 1;
  if (cs.size() == 1 && std::isalpha((unsigned char)cs[0])) {
    return (std::toupper((unsigned char)cs[0]) - 'A') + 1;
  }
  int v = atoi(cs.c_str());
  return (v > 0) ? v : 1;
}

static std::vector<RefAtomRec> parseRefStructFile(const std::string& path) {
  std::vector<RefAtomRec> out;
  if (path.empty()) return out;
  std::ifstream ifs(path);
  if (!ifs) {
    fprintf(stderr, "[STEER_REF] warning: cannot open %s\n", path.c_str());
    return out;
  }
  bool isCif = (path.size() >= 4 && path.substr(path.size() - 4) == ".cif");
  std::string line;
  if (!isCif) {
    while (std::getline(ifs, line)) {
      if (line.size() < 54) continue;
      bool isAtom = (line.compare(0, 4, "ATOM") == 0);
      bool isHet = (line.compare(0, 6, "HETATM") == 0);
      if (!isAtom && !isHet) continue;
      std::string aname = line.substr(12, 4);
      aname.erase(std::remove_if(aname.begin(), aname.end(), [](unsigned char c){ return std::isspace(c); }), aname.end());
      std::string ch(1, line[21]);
      int resSeq = atoi(line.substr(22, 4).c_str());
      float x = (float)atof(line.substr(30, 8).c_str());
      float y = (float)atof(line.substr(38, 8).c_str());
      float z = (float)atof(line.substr(46, 8).c_str());
      out.push_back({chainStrToAsym(ch), resSeq, aname, isHet, x, y, z});
    }
    return out;
  }
  // Minimal mmCIF _atom_site parser
  std::vector<std::string> cols;
  bool inAtomLoop = false;
  int idxGroup = -1, idxAtom = -1, idxAsym = -1, idxAuthAsym = -1, idxSeq = -1, idxAuthSeq = -1;
  int idxX = -1, idxY = -1, idxZ = -1;
  while (std::getline(ifs, line)) {
    size_t a = 0;
    while (a < line.size() && std::isspace((unsigned char)line[a])) ++a;
    if (a >= line.size() || line[a] == '#') continue;
    if (line.compare(a, 5, "loop_") == 0) {
      cols.clear();
      inAtomLoop = false;
      idxGroup = idxAtom = idxAsym = idxAuthAsym = idxSeq = idxAuthSeq = idxX = idxY = idxZ = -1;
      continue;
    }
    if (line[a] == '_') {
      if (line.compare(a, 11, "_atom_site.") == 0) {
        inAtomLoop = true;
        std::string col = line.substr(a + 11);
        size_t sp = col.find_first_of(" \t\r\n");
        if (sp != std::string::npos) col = col.substr(0, sp);
        int ci = (int)cols.size();
        cols.push_back(col);
        if (col == "group_PDB") idxGroup = ci;
        else if (col == "label_atom_id") idxAtom = ci;
        else if (col == "label_asym_id") idxAsym = ci;
        else if (col == "auth_asym_id") idxAuthAsym = ci;
        else if (col == "label_seq_id") idxSeq = ci;
        else if (col == "auth_seq_id") idxAuthSeq = ci;
        else if (col == "Cartn_x") idxX = ci;
        else if (col == "Cartn_y") idxY = ci;
        else if (col == "Cartn_z") idxZ = ci;
      } else {
        inAtomLoop = false;
      }
      continue;
    }
    if (!inAtomLoop || idxX < 0 || idxY < 0 || idxZ < 0 || idxAtom < 0) continue;
    if (line.compare(a, 5, "ATOM ") != 0 && line.compare(a, 7, "HETATM ") != 0) {
      if (line[a] == '_') inAtomLoop = false;
      continue;
    }
    std::istringstream iss(line);
    std::vector<std::string> toks;
    std::string tk;
    while (iss >> tk) toks.push_back(tk);
    const int need = std::max({idxAtom, idxX, idxY, idxZ});
    if ((int)toks.size() <= need) continue;
    bool isHet = (idxGroup >= 0 && idxGroup < (int)toks.size() && toks[idxGroup] == "HETATM");
    std::string aname = toks[idxAtom];
    if (aname.size() >= 2 && (aname.front() == '"' || aname.front() == '\'')) aname = aname.substr(1, aname.size() - 2);
    std::string ch = (idxAsym >= 0 && idxAsym < (int)toks.size()) ? toks[idxAsym]
                   : ((idxAuthAsym >= 0 && idxAuthAsym < (int)toks.size()) ? toks[idxAuthAsym] : "A");
    int seq = 0;
    if (idxSeq >= 0 && idxSeq < (int)toks.size() && toks[idxSeq] != "." && toks[idxSeq] != "?") seq = atoi(toks[idxSeq].c_str());
    else if (idxAuthSeq >= 0 && idxAuthSeq < (int)toks.size()) seq = atoi(toks[idxAuthSeq].c_str());
    float x = (float)atof(toks[idxX].c_str());
    float y = (float)atof(toks[idxY].c_str());
    float z = (float)atof(toks[idxZ].c_str());
    out.push_back({chainStrToAsym(ch), seq, aname, isHet, x, y, z});
  }
  return out;
}

// ---------------------------------------------------------------------------
// Wave 2 Kernels: Rank #3 (OPM/TriMul Cross-Domain Damping) +
//                 Mech #1 (Auto-Sched COM) + Rank #2 (Coord LL & vdW)
// ---------------------------------------------------------------------------
template <class PT>
__device__ __forceinline__ float loadPairElem(const void* p, size_t idx) {
  return (float)reinterpret_cast<const PT*>(p)[idx];
}
template <>
__device__ __forceinline__ float loadPairElem<__nv_bfloat16>(const void* p, size_t idx) {
  return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[idx]);
}
template <>
__device__ __forceinline__ float loadPairElem<half>(const void* p, size_t idx) {
  return __half2float(reinterpret_cast<const half*>(p)[idx]);
}

template <class PT>
__device__ __forceinline__ void storePairElem(void* p, size_t idx, float v) {
  reinterpret_cast<PT*>(p)[idx] = v;
}
template <>
__device__ __forceinline__ void storePairElem<__nv_bfloat16>(void* p, size_t idx, float v) {
  reinterpret_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16(v);
}
template <>
__device__ __forceinline__ void storePairElem<half>(void* p, size_t idx, float v) {
  reinterpret_cast<half*>(p)[idx] = __float2half(v);
}

template <class PT>
__global__ void __launch_bounds__(256) steerSuppressDecoyPairK(
    void* __restrict__ pair,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    int n, int C, float alpha, int hasPpResB) {
  const size_t total = (size_t)n * (size_t)n * (size_t)C;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const size_t ij = idx / (size_t)C;
  const int i = (int)(ij / (size_t)n);
  const int j = (int)(ij % (size_t)n);
  const uint8_t ri = role[i], rj = role[j];
  const bool iLig = ((ri & 3u) == 2u), jLig = ((rj & 3u) == 2u);
  const bool iMaskedProt = ((ri & 3u) == 1u), jMaskedProt = ((rj & 3u) == 1u);
  const bool sameChain = ((resPos[i] >> 16) == (resPos[j] >> 16));
  const bool iPp = ((ri & 4u) != 0u), jPp = ((rj & 4u) != 0u);
  const bool iPpB = ((ri & 8u) != 0u), jPpB = ((rj & 8u) != 0u);
  const bool isAbI = ((ri & (4u | 32u)) != 0u), isAbJ = ((rj & (4u | 32u)) != 0u);
  const bool isInertI = ((ri & 32u) != 0u), isInertJ = ((rj & 32u) != 0u);
  const bool isAgI = ((ri & 16u) == 0u) && !isAbI, isAgJ = ((rj & 16u) == 0u) && !isAbJ;
  const bool hitInert = !sameChain && ((isInertI && isAgJ) || (isInertJ && isAgI));
  const bool hit = ((iLig && jMaskedProt) || (jLig && iMaskedProt)) ||
                   (!sameChain && hasPpResB && ((iPp && jPpB) || (jPp && iPpB))) ||
                   hitInert;
  if (!hit) return;
  storePairElem<PT>(pair, idx, loadPairElem<PT>(pair, idx) * alpha);
}

template <class PT>
__global__ void __launch_bounds__(256) steerNeutralizeConfPairK(
    void* __restrict__ pair,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    int n, int C, float alpha, int mode) {
  const size_t total = (size_t)n * (size_t)n * (size_t)C;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const size_t ij = idx / (size_t)C;
  const int i = (int)(ij / (size_t)n);
  const int j = (int)(ij % (size_t)n);
  if ((resPos[i] >> 16) == (resPos[j] >> 16)) return;
  const uint8_t ri = role[i], rj = role[j];
  const bool iAnyL = (ri & 16u) != 0u, jAnyL = (rj & 16u) != 0u;
  bool hit = false;
  if (iAnyL || jAnyL) {
    hit = ((mode & 1) != 0) && (((ri & 3u) == 2u) || ((rj & 3u) == 2u));
  } else if ((mode & 2) != 0) {
    hit = true;
  }
  if (!hit) return;
  storePairElem<PT>(pair, idx, loadPairElem<PT>(pair, idx) * alpha);
}

template <class PT>
__global__ void __launch_bounds__(256) steerPairDampK(
    void* __restrict__ pair,
    const void* __restrict__ zPre,
    const uint8_t* __restrict__ role,
    const int* __restrict__ resPos,
    const int* __restrict__ dPassIdx,
    int n, int C, float gamma, int minSep, int maxPass, int requireCrossDomain, int ppSameChainOnly) {
  if (maxPass >= 0 && dPassIdx && (*dPassIdx > maxPass)) return;
  const size_t total = (size_t)n * (size_t)n * (size_t)C;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const size_t ij = idx / (size_t)C;
  const int i = (int)(ij / (size_t)n);
  const int j = (int)(ij % (size_t)n);

  const uint8_t ri = role[i];
  const uint8_t rj = role[j];
  if ((ri & 16u) != 0u || (rj & 16u) != 0u) return; // protein-protein only
  if (ppSameChainOnly && (resPos[i] >> 16) != (resPos[j] >> 16)) return;

  const int sep = resPos[i] - resPos[j];
  if ((sep < 0 ? -sep : sep) < minSep) return;

  if (requireCrossDomain) {
    const bool iD1 = (ri & 4u) != 0u;
    const bool jD1 = (rj & 4u) != 0u;
    if (iD1 == jD1) return;
  }

  const float vPre = loadPairElem<PT>(zPre, idx);
  const float vPost = loadPairElem<PT>(pair, idx);
  storePairElem<PT>(pair, idx, vPre + gamma * (vPost - vPre));
}

// Compute per-sample COM of a subset of atoms: outCom[ns * 3]
__global__ void __launch_bounds__(256) steerComK(
    const float* __restrict__ d,
    const int* __restrict__ atomIdx,
    int nSub, size_t atoms, int ns,
    float* __restrict__ outCom) {
  const int s = (int)blockIdx.x;
  if (s >= ns || nSub <= 0) return;
  const int tid = (int)threadIdx.x;
  const float* x = d + (size_t)s * atoms * 3u;
  float sx = 0.0f, sy = 0.0f, sz = 0.0f;
  for (int i = tid; i < nSub; i += (int)blockDim.x) {
    const size_t a = (size_t)atomIdx[i];
    sx += x[a * 3u + 0u];
    sy += x[a * 3u + 1u];
    sz += x[a * 3u + 2u];
  }
  __shared__ float sBuf[24];
  const int warp = tid >> 5, lane = tid & 31;
  sx = warpSum32(sx); sy = warpSum32(sy); sz = warpSum32(sz);
  if (lane == 0) { sBuf[warp * 3 + 0] = sx; sBuf[warp * 3 + 1] = sy; sBuf[warp * 3 + 2] = sz; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    for (int w = 0; w < 8; ++w) { tx += sBuf[w * 3 + 0]; ty += sBuf[w * 3 + 1]; tz += sBuf[w * 3 + 2]; }
    const float inv = 1.0f / (float)nSub;
    outCom[s * 3 + 0] = tx * inv;
    outCom[s * 3 + 1] = ty * inv;
    outCom[s * 3 + 2] = tz * inv;
  }
}

// Rank #2A: Pairwise inter-ligand heavy-atom repulsion (distinct ligand chains)
__global__ void __launch_bounds__(256) steerCoordLlK(
    const float* __restrict__ dIn,
    float* __restrict__ dForce,
    const int* __restrict__ ligAtoms,
    const int* __restrict__ ligAsym,
    int nLig, size_t atoms, int ns, float kLl, float rLl) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)ns * (size_t)nLig;
  if (tid >= total) return;
  const int s = (int)(tid / (size_t)nLig);
  const int idxA = (int)(tid % (size_t)nLig);
  const int a = ligAtoms[idxA];
  const int ca = ligAsym[idxA];
  const float* x = dIn + (size_t)s * atoms * 3u;
  const float ax = x[(size_t)a * 3u + 0u];
  const float ay = x[(size_t)a * 3u + 1u];
  const float az = x[(size_t)a * 3u + 2u];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  const float r2 = rLl * rLl;
  for (int idxB = 0; idxB < nLig; ++idxB) {
    if (ligAsym[idxB] == ca) continue;
    const int b = ligAtoms[idxB];
    const float dx = ax - x[(size_t)b * 3u + 0u];
    const float dy = ay - x[(size_t)b * 3u + 1u];
    const float dz = az - x[(size_t)b * 3u + 2u];
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < r2) {
      const float dist = sqrtf(d2 + 1e-8f);
      const float mag = kLl * (rLl - dist) / dist;
      fx += mag * dx;
      fy += mag * dy;
      fz += mag * dz;
    }
  }
  float* out = dForce + ((size_t)s * atoms + (size_t)a) * 3u;
  atomicAdd(out + 0, fx);
  atomicAdd(out + 1, fy);
  atomicAdd(out + 2, fz);
}

// Rank #2A2: Pairwise inter-ligand COM repulsion (breaks exact identical-copy overlap!)
__global__ void __launch_bounds__(128) steerCoordLlComK(
    const float* __restrict__ dIn,
    float* __restrict__ dForce,
    const int* __restrict__ chainOff,
    const int* __restrict__ chainAtoms,
    int nChains, size_t atoms, int ns, float kLl, float rCom) {
  const int s = (int)blockIdx.x;
  if (s >= ns || nChains < 2) return;
  if (threadIdx.x != 0) return;
  const float* x = dIn + (size_t)s * atoms * 3u;
  float* fBase = dForce + (size_t)s * atoms * 3u;
  float com[16][3];
  const int nc = (nChains > 16) ? 16 : nChains;
  for (int c = 0; c < nc; ++c) {
    const int lo = chainOff[c], hi = chainOff[c + 1];
    float sx = 0, sy = 0, sz = 0;
    for (int i = lo; i < hi; ++i) {
      const size_t a = (size_t)chainAtoms[i];
      sx += x[a * 3u + 0u]; sy += x[a * 3u + 1u]; sz += x[a * 3u + 2u];
    }
    const float inv = (hi > lo) ? (1.0f / (float)(hi - lo)) : 0.0f;
    com[c][0] = sx * inv; com[c][1] = sy * inv; com[c][2] = sz * inv;
  }
  for (int c1 = 0; c1 < nc; ++c1) {
    for (int c2 = c1 + 1; c2 < nc; ++c2) {
      float dx = com[c1][0] - com[c2][0];
      float dy = com[c1][1] - com[c2][1];
      float dz = com[c1][2] - com[c2][2];
      float dist = sqrtf(dx * dx + dy * dy + dz * dz);
      if (dist < rCom) {
        if (dist < 1e-3f) {
          // Deterministic symmetry-breaking unit vector for exact copy collapse
          const float ang = 1.6180339f * (float)(s * 7 + c1 * 3 + c2);
          dx = cosf(ang); dy = sinf(ang); dz = 0.25f;
          dist = sqrtf(dx * dx + dy * dy + dz * dz);
        }
        const float mag = kLl * (rCom - dist) / dist;
        const float w1 = (c1 == 0) ? 0.15f : 0.50f;
        const float w2 = (c1 == 0) ? 0.85f : 0.50f;
        const float fx1 = w1 * mag * dx, fy1 = w1 * mag * dy, fz1 = w1 * mag * dz;
        const float fx2 = w2 * mag * dx, fy2 = w2 * mag * dy, fz2 = w2 * mag * dz;
        for (int i = chainOff[c1]; i < chainOff[c1 + 1]; ++i) {
          const size_t a = (size_t)chainAtoms[i];
          atomicAdd(fBase + a * 3u + 0u, fx1);
          atomicAdd(fBase + a * 3u + 1u, fy1);
          atomicAdd(fBase + a * 3u + 2u, fz1);
        }
        for (int i = chainOff[c2]; i < chainOff[c2 + 1]; ++i) {
          const size_t a = (size_t)chainAtoms[i];
          atomicAdd(fBase + a * 3u + 0u, -fx2);
          atomicAdd(fBase + a * 3u + 1u, -fy2);
          atomicAdd(fBase + a * 3u + 2u, -fz2);
        }
      }
    }
  }
}

// Rank #2B: Soft non-bonded P-L heavy-atom steric repulsion
__global__ void __launch_bounds__(256) steerCoordVdwK(
    const float* __restrict__ dIn,
    float* __restrict__ dForce,
    const int* __restrict__ ligAtoms,
    int nLig,
    const int* __restrict__ protAtoms,
    int nProt,
    size_t atoms, int ns, float kVdw, float rVdw) {
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)ns * (size_t)nLig;
  if (tid >= total) return;
  const int s = (int)(tid / (size_t)nLig);
  const int idxL = (int)(tid % (size_t)nLig);
  const int a = ligAtoms[idxL];
  const float* x = dIn + (size_t)s * atoms * 3u;
  float* fBase = dForce + (size_t)s * atoms * 3u;
  const float ax = x[(size_t)a * 3u + 0u];
  const float ay = x[(size_t)a * 3u + 1u];
  const float az = x[(size_t)a * 3u + 2u];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  const float r2 = rVdw * rVdw;
  for (int idxP = 0; idxP < nProt; ++idxP) {
    const int b = protAtoms[idxP];
    const float dx = ax - x[(size_t)b * 3u + 0u];
    const float dy = ay - x[(size_t)b * 3u + 1u];
    const float dz = az - x[(size_t)b * 3u + 2u];
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < r2) {
      const float dist = sqrtf(d2 + 1e-8f);
      const float mag = kVdw * (rVdw - dist) / dist;
      const float gx = mag * dx, gy = mag * dy, gz = mag * dz;
      fx += 0.7f * gx;
      fy += 0.7f * gy;
      fz += 0.7f * gz;
      atomicAdd(fBase + (size_t)b * 3u + 0u, -0.3f * gx);
      atomicAdd(fBase + (size_t)b * 3u + 1u, -0.3f * gy);
      atomicAdd(fBase + (size_t)b * 3u + 2u, -0.3f * gz);
    }
  }
  atomicAdd(fBase + (size_t)a * 3u + 0u, fx);
  atomicAdd(fBase + (size_t)a * 3u + 1u, fy);
  atomicAdd(fBase + (size_t)a * 3u + 2u, fz);
}

__global__ void __launch_bounds__(256) steerApplyClampedForceK(
    const float* __restrict__ dIn,
    const float* __restrict__ dForce,
    float* __restrict__ dOut,
    size_t totalAtoms, float maxDisp) {
  const size_t a = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (a >= totalAtoms) return;
  const float fx = dForce[a * 3u + 0u];
  const float fy = dForce[a * 3u + 1u];
  const float fz = dForce[a * 3u + 2u];
  const float norm = sqrtf(fx * fx + fy * fy + fz * fz);
  const float sc = (norm > maxDisp && norm > 1e-6f) ? (maxDisp / norm) : 1.0f;
  dOut[a * 3u + 0u] = dIn[a * 3u + 0u] + fx * sc;
  dOut[a * 3u + 1u] = dIn[a * 3u + 1u] + fy * sc;
  dOut[a * 3u + 2u] = dIn[a * 3u + 2u] + fz * sc;
}

} // namespace

// ---------------------------------------------------------------------------
// Public extern "C" API
// ---------------------------------------------------------------------------
extern "C" {

int steer_sp_rand_seed(void) { return cfg().spRandSeed; }
int steer_sp_audit_enabled(void) { return cfg().spAudit; }

void steer_set_trunk_suppress(int on) { g_st.suppressTrunk = (on != 0); }
void steer_set_diff_suppress(int on) { g_st.suppressDiff = (on != 0); }

int steer_trunk_enabled(void) {
  if (g_st.suppressTrunk) return 0;
  const auto& c = cfg();
  const bool plOn = ((c.where & 1) != 0 && hasAnyPlOpTrunk(c));
  const bool llOn = ((c.where & 1) != 0 && hasAnyLlOp(c));
  const bool ppOn = ((effectivePpWhere(c) & 1) != 0 && hasAnyPpOp(c));
  const bool b2dOn = (!c.bias2dBin.empty() && (c.where == 0 || (c.where & 1) != 0));
  return (plOn || llOn || ppOn || b2dOn) ? 1 : 0;
}

int steer_diff_enabled(void) {
  if (g_st.suppressDiff) return 0;
  const auto& c = cfg();
  const bool plOn = ((c.where & 2) != 0 && hasAnyPlOpDiff(c));
  const bool llOn = ((c.where & 2) != 0 && hasAnyLlOp(c));
  const bool ppOn = ((effectivePpWhere(c) & 2) != 0 && hasAnyPpOp(c));
  const bool b2dDiffOn = (!c.bias2dBin.empty() && c.bias2dDiff != 0);
  return (plOn || llOn || ppOn || b2dDiffOn) ? 1 : 0;
}

int steer_diff_anneal_step(void) {
  const auto& c = cfg();
  if (!steer_diff_enabled()) return 0;
  return (c.diffMaxStep > 0 && c.diffMaxStep < 200) ? c.diffMaxStep : 0;
}

float steer_until_sigma(void) {
  const auto& c = cfg();
  if (c.untilSigmaExplicit) return (c.untilSigma > 0.0f) ? c.untilSigma : 0.0f;
  if (steer_diff_enabled() && c.diffMaxStep == 0) return 2.8f;
  return 0.0f;
}

float steer_mid_sigma(void) {
  const auto& c = cfg();
  const float u = steer_until_sigma();
  return (c.midSigma > u) ? c.midSigma : 0.0f;
}

int steer_auto_sched_enabled(void) {
  return cfg().autoSched != 0 ? 1 : 0;
}

float steer_auto_sched_tol(void) {
  return cfg().autoTol;
}

float steer_auto_sched_min_sigma(void) {
  return cfg().autoMinSigma;
}

int steer_needs_clean_backup(void) {
  return (steer_diff_anneal_step() > 0 || steer_sdedit_sigma() > 0.0f ||
          steer_until_sigma() > 0.0f || steer_mid_sigma() > 0.0f ||
          steer_auto_sched_enabled() != 0) ? 1 : 0;
}

int steer_coord_enabled(void) {
  const auto& c = cfg();
  return (c.coordLl != 0 || c.coordVdw != 0 || c.coordExclOn) ? 1 : 0;
}

int steer_auto_hinge_enabled(void) {
  return cfg().autoHinge != 0 ? 1 : 0;
}

int steer_opm_damping_enabled(void) {
  if (g_st.suppressTrunk) return 0;
  const auto& c = cfg();
  return (c.opmGamma < 0.9999f) ? 1 : 0;
}

int steer_trimul_damping_enabled(void) {
  if (g_st.suppressTrunk) return 0;
  const auto& c = cfg();
  return (c.trimulGamma < 0.9999f) ? 1 : 0;
}

float steer_funnel_sigma(void) {
  const auto& c = cfg();
  return (c.funnelSigma > 0.0f) ? c.funnelSigma : 0.0f;
}

int steer_wants_per_seed_batch(void) {
  const auto& c = cfg();
  return (((c.where & 2) != 0 && c.plDrop > 0.0f)) ? 1 : 0;
}

float steer_sdedit_sigma(void) {
  const auto& c = cfg();
  return (c.sdeditSigma > 0.0f) ? c.sdeditSigma : 0.0f;
}

int steer_sdedit_stop(void) {
  const auto& c = cfg();
  return (c.sdeditStop > 0) ? c.sdeditStop : 200;
}

int steer_chiral_enabled(void) {
  return (cfg().chiralFix != 0 && (g_st.chiralAtoms == 0 || g_st.chiralActiveCount > 0)) ? 1 : 0;
}

static bool steerAnyActive(void) {
  const auto& c = cfg();
  return steer_trunk_enabled() || steer_diff_enabled() || c.chiralFix != 0 ||
         c.coordLl != 0 || c.coordVdw != 0 || c.coordExclOn ||
         c.autoHinge != 0 || c.confNeutral != 0 || c.sdeditSigma > 0.0f ||
         c.funnelSigma > 0.0f || c.opmGamma < 0.9999f || c.trimulGamma < 0.9999f ||
         c.pairSuppressAlpha >= -10.0f || c.distoBranch != 0 || !c.ppInertResSpec.empty();
}

void steer_apply_env_veto(void) {
  if (!steerAnyActive()) return;
  setenv("AF3_TOK_SP", "0", 1);
  setenv("AF3_ATOM_TOMA", "0", 1);
  setenv("AF3_I8_TRIM", "0", 1);
  setenv("AF3_TRUNK_COARSE_I8", "0", 1);
}

void steer_apply_model_preset(const char* family, int recycles) {
  if (!steerAnyActive() || !family || !*family) return;
  auto& c = g_cfg;
  if (strstr(family, "rosettafold3") || strstr(family, "rf3")) {
    if (!c.whereExplicit) c.where = 2;
    if (!c.chiralExplicit) c.chiralFix = 0;
    setenv("AF3_ROWCOL8", "0", 1);
    setenv("AF3_ROWCOL1", "0", 1);
  } else if (strstr(family, "boltz2")) {
    if (!getenv("AF3_STEER_SKIP_DIFF_B0")) c.skipDiffB0 = 1;
    if (!c.trunkPlTempExplicit && c.plTemp > 1.0f) c.trunkPlTemp = 1.0f + 0.35f * (c.plTemp - 1.0f);
    if (!getenv("AF3_ATOM_LATE_SIGMA")) setenv("AF3_ATOM_LATE_SIGMA", "4.0", 1);
    setenv("AF3_ROWCOL8", "0", 1);
    setenv("AF3_ROWCOL1", "0", 1);
  } else if (strstr(family, "chai") || strstr(family, "protenix") || strstr(family, "intellifold")) {
    if (!getenv("AF3_STEER_TRUNK_MAXPASS") && recycles > 0) {
      c.trunkMaxPass = std::min(c.trunkMaxPass, std::max(1, recycles / 2));
    }
    setenv("AF3_ROWCOL8", "0", 1);
    setenv("AF3_ROWCOL1", "0", 1);
    if (strstr(family, "protenix") && !getenv("AF3_ATOM_LATE_SIGMA")) setenv("AF3_ATOM_LATE_SIGMA", "1.0", 1);
  } else if (strstr(family, "opendde") || strstr(family, "mol1") || strstr(family, "mol-1")) {
    setenv("AF3_ROWCOL8", "0", 1);
    setenv("AF3_ROWCOL1", "0", 1);
  }
}

int steer_atom_tp_enabled(void) {
  const auto& c = cfg();
  return (c.atomTp != 0 && steer_diff_enabled()) ? 1 : 0;
}

float* steer_clean_atom_tp(void) {
  return g_st.cleanTpSaved ? g_st.dCleanTp : nullptr;
}

int steer_conf_neutral_enabled(void) {
  return cfg().confNeutral != 0 ? 1 : 0;
}

float steer_conf_neutral_alpha(void) {
  return cfg().confAlpha;
}

int steer_conf_neutral_mode(void) {
  const auto& c = cfg();
  if (!c.confNeutral) return 0;
  int mode = 0;
  if (g_st.nLigand > 0) mode |= 1;
  if (g_st.nLigand == 0 || hasAnyPpOp(c)) mode |= 2;
  return mode;
}

void steer_neutralize_conf_pair(void* pair, int n, int C, int pairDtype, cudaStream_t stream) {
  const auto& c = cfg();
  if (!c.confNeutral || !pair || !g_st.dRole || !g_st.dResPos || n != g_st.n || C <= 0) return;
  const int mode = steer_conf_neutral_mode();
  if (mode == 0) return;
  const size_t total = (size_t)n * (size_t)n * (size_t)C;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  if (pairDtype == 0) {
    steerNeutralizeConfPairK<float><<<grid, 256, 0, stream>>>(pair, g_st.dRole, g_st.dResPos, n, C, c.confAlpha, mode);
  } else if (pairDtype == 1) {
    steerNeutralizeConfPairK<__nv_bfloat16><<<grid, 256, 0, stream>>>(pair, g_st.dRole, g_st.dResPos, n, C, c.confAlpha, mode);
  } else {
    steerNeutralizeConfPairK<half><<<grid, 256, 0, stream>>>(pair, g_st.dRole, g_st.dResPos, n, C, c.confAlpha, mode);
  }
}

const uint8_t* steer_role_dev(void) {
  return g_st.dRole;
}

const int* steer_respos_dev(void) {
  return g_st.dResPos;
}

void steer_init_fold(int n, const int* asymId, const int* isLigand, const int* residueIndex,
                     uint64_t seed, cudaStream_t stream) {
  const auto& c = cfg();
  g_st.n = n;
  g_st.foldSeed = seed;
  g_st.batchSeed = seed;
  g_st.passIdx = 0;
  g_st.cleanSaved = false;
  g_st.cleanTpSaved = false;
  g_st.chiralCount = 0;
  g_st.chiralActiveCount = 0;
  g_st.chiralAtoms = 0;
  g_st.lastChiralTHat = 1e9f;
  g_st.chiralReflectMask = 0;
  g_st.hasIntraGuard = false;
  g_st.hasPairBias2D = false;
  g_st.nChains = 0;
  g_st.trunkCalls = 0;
  g_st.diffPrepCalls = 0;
  g_st.diffRestoreCalls = 0;
  g_st.randCalls = 0;
  g_st.chiralCalls = 0;
  g_st.atomTpCalls = 0;
  g_st.coordCalls = 0;
  g_st.funnelCalls = 0;
  g_st.opmDampCalls = 0;
  g_st.triMulDampCalls = 0;
  g_st.autoHingeDone = false;
  g_st.suppressTrunk = false;
  g_st.suppressDiff = false;

  if (c.spRandSeed != 0 || steer_trunk_enabled() || steer_trimul_damping_enabled() || steer_opm_damping_enabled() ||
      c.distoBranch != 0 || c.pairSuppressAlpha >= -10.0f) ensurePassIdxDev(stream);
  if (c.spAudit > 0) ensureAuditDev(stream);
  if (c.headCap > 0.0f) ensureHeadScaleDev(2048); // pre-allocate outside CUDA graph capture!

  if (!steer_trunk_enabled() && !steer_diff_enabled() && !steer_conf_neutral_enabled() &&
      !steer_atom_tp_enabled() && !steer_auto_hinge_enabled() && !steer_opm_damping_enabled() &&
      !steer_trimul_damping_enabled() && !steer_coord_enabled() && !steer_auto_sched_enabled() &&
      steer_funnel_sigma() <= 0.0f && c.distoBranch == 0 && c.distoLog == 0 &&
      c.pairSuppressAlpha < -10.0f) return;

  const auto maskRanges = parseResSpec(c.maskResSpec);
  const auto attractRanges = parseResSpec(c.attractResSpec);
  const auto ppRanges = parseResSpec(c.ppResSpec);
  const auto ppRangesB = parseResSpec(c.ppResBSpec);
  const auto ppInertRanges = parseResSpec(c.ppInertResSpec);
  const auto ligAsyms = parseAsymSet(c.ligAsymSpec);
  g_st.nPpInert = 0;

  g_st.hRole.assign(n, 0);
  g_st.hAsym.assign(n, 1);
  g_st.hResIdx.assign(n, 0);
  g_st.hResPos.assign(n, 0);
  g_st.hCompId.assign(n, 0);
  std::vector<std::pair<int, int>> asymToComp;
  if (!c.compSpec.empty()) {
    int compIdx = 1;
    size_t pos = 0;
    while (pos < c.compSpec.size()) {
      size_t semi = c.compSpec.find(';', pos);
      if (semi == std::string::npos) semi = c.compSpec.size();
      auto grp = parseAsymSet(c.compSpec.substr(pos, semi - pos));
      for (int a : grp) asymToComp.push_back({a, compIdx});
      if (!grp.empty()) ++compIdx;
      pos = semi + 1;
    }
  }
  g_st.nMasked = 0;
  g_st.nAttract = 0;
  g_st.nPpRes = 0;
  g_st.nPpResB = 0;
  g_st.nLigand = 0;
  g_st.nAnyLigand = 0;
  g_st.nProt = 0;

  std::vector<int> uniqChains;
  for (int i = 0; i < n; ++i) {
    const int asy = asymId ? asymId[i] : 1;
    if (std::find(uniqChains.begin(), uniqChains.end(), asy) == uniqChains.end()) uniqChains.push_back(asy);
    const int res = residueIndex ? residueIndex[i] : (i + 1);
    const int resClamped = std::max(0, std::min(65535, res));
    const bool lig = (isLigand && isLigand[i] != 0);
    g_st.hAsym[i] = asy;
    g_st.hResIdx[i] = res;
    g_st.hResPos[i] = asy * 65536 + resClamped;
    int cid = 1000 + asy;
    for (const auto& kv : asymToComp) { if (kv.first == asy) { cid = kv.second; break; } }
    g_st.hCompId[i] = cid;
    if (lig) {
      ++g_st.nAnyLigand;
      const bool steered = c.ligAsymSpec.empty() || matchAsymSet(ligAsyms, asy);
      g_st.hRole[i] = steered ? (uint8_t)(2u | 16u) : (uint8_t)16u;
      if (steered) ++g_st.nLigand;
    } else {
      ++g_st.nProt;
      uint8_t rcode = 0;
      if (!maskRanges.empty() && matchRanges(maskRanges, asy, res)) {
        rcode = 1;
        ++g_st.nMasked;
      } else if (!attractRanges.empty() && matchRanges(attractRanges, asy, res)) {
        rcode = 3;
        ++g_st.nAttract;
      }
      if (!ppRanges.empty() && matchRanges(ppRanges, asy, res)) {
        rcode |= 4u;
        ++g_st.nPpRes;
      }
      if (!ppRangesB.empty() && matchRanges(ppRangesB, asy, res)) {
        rcode |= 8u;
        ++g_st.nPpResB;
      }
      if (!ppInertRanges.empty() && matchRanges(ppInertRanges, asy, res)) {
        rcode |= 32u;
        ++g_st.nPpInert;
      }
      g_st.hRole[i] = rcode;
    }
  }
  g_st.nChains = (int)uniqChains.size();

  if (n > g_st.dRoleCap) {
    if (g_st.dRole) cudaFree(g_st.dRole);
    if (g_st.dResPos) cudaFree(g_st.dResPos);
    if (g_st.dCompId) cudaFree(g_st.dCompId);
    cudaMalloc(&g_st.dRole, (size_t)n * sizeof(uint8_t));
    cudaMalloc(&g_st.dResPos, (size_t)n * sizeof(int));
    cudaMalloc(&g_st.dCompId, (size_t)n * sizeof(int));
    g_st.dRoleCap = n;
  }
  cudaMemcpyAsync(g_st.dRole, g_st.hRole.data(), (size_t)n * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dResPos, g_st.hResPos.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dCompId, g_st.hCompId.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice, stream);
  if (g_st.dHasPpResB) {
    int hFlag = (g_st.nPpResB > 0) ? 1 : 0;
    cudaMemcpyAsync(g_st.dHasPpResB, &hFlag, sizeof(int), cudaMemcpyHostToDevice, stream);
  }

  // Direct 2D Pair-Attention Bias: load & cudaMemcpy ONCE outside CUDA graph capture
  g_st.posIdx.clear();
  g_st.posW.clear();
  g_st.posWSum = 0.0;
  g_st.adaptEffCap = 0;
  g_st.hBias2D.clear();
  g_st.negIdx.clear();
  g_st.negMask.clear();
  g_st.adaptReleased = false;
  g_st.adaptReleasePass = -1;
  g_st.adaptStopNow = false;
  g_st.adaptAborted = false;
  g_st.adaptRevertAction = 0;
  g_st.adaptReleaseMSeed = 0.0f;
  g_st.adaptMSeedHist.clear();
  g_st.adaptMSeedBarHist.clear();
  g_st.adaptDpHist.clear();
  g_st.adaptPrevCp.clear();
  g_st.diagPasses.clear();
  g_st.diagKf0.clear();
  g_st.diagKfPStar.clear();
  g_st.diagKfRStop.clear();
  g_st.diagStopReason.clear();
  g_st.diagWritten = false;
  g_cfg.bias2dPassHi = c.bias2dPassHiOrig;
  if (g_st.dBias2dPassHi) {
    int hi = g_cfg.bias2dPassHi;
    cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
  }
  if (!c.bias2dBin.empty() && n > 0) {
    const size_t nElems = (size_t)n * (size_t)n;
    const size_t expBytes = nElems * sizeof(half);
    std::ifstream bf(c.bias2dBin, std::ios::binary | std::ios::ate);
    if (!bf) {
      fprintf(stderr, "[STEER_BIAS2D] WARN: cannot open %s — ignoring\n", c.bias2dBin.c_str());
    } else {
      const std::streamoff sz = bf.tellg();
      if (sz < 0 || (size_t)sz != expBytes) {
        fprintf(stderr, "[STEER_BIAS2D] WARN: size mismatch for %s (got %lld bytes, expected %zu for n=%d) — ignoring\n",
                c.bias2dBin.c_str(), (long long)sz, expBytes, n);
      } else {
        bf.seekg(0, std::ios::beg);
        std::vector<half> hBias2D(nElems);
        if (bf.read(reinterpret_cast<char*>(hBias2D.data()), (std::streamsize)expBytes)) {
          if (nElems > g_st.dPairBias2DCap) {
            if (g_st.dPairBias2D) cudaFree(g_st.dPairBias2D);
            cudaMalloc(&g_st.dPairBias2D, expBytes);
            g_st.dPairBias2DCap = nElems;
          }
          cudaMemcpy(g_st.dPairBias2D, hBias2D.data(), expBytes, cudaMemcpyHostToDevice);
          g_st.hasPairBias2D = true;
          const bool needDiag = !c.diagJson.empty();
          if (needDiag) {
            g_st.hBias2D.resize(nElems);
            for (size_t e = 0; e < nElems; ++e) g_st.hBias2D[e] = __half2float(hBias2D[e]);
          }
          if (c.adaptRelease || c.adaptScout || needDiag) {
            const bool isUniv = (c.adaptMode == "universal" || c.adaptMode.empty());
            const float posThr = isUniv ? 0.0f : ((c.adaptMode == "plateau") ? 0.3f : 0.5f);
            if (c.adaptScout) g_st.negMask.assign(nElems, 0u);
            std::map<int, std::set<int>> compActiveToks;
            for (int i = 0; i < n; ++i) {
              const size_t rowOff = (size_t)i * (size_t)n;
              for (int j = i + 1; j < n; ++j) {
                const float v = __half2float(hBias2D[rowOff + (size_t)j]);
                if (v > posThr && (!isUniv || (j - i) > 4)) {
                  g_st.posIdx.push_back(rowOff + (size_t)j);
                  if (isUniv) {
                    g_st.posW.push_back(v);
                    g_st.posWSum += (double)v;
                  }
                  const int ci = (i < (int)g_st.hCompId.size()) ? g_st.hCompId[i] : g_st.hAsym[i];
                  const int cj = (j < (int)g_st.hCompId.size()) ? g_st.hCompId[j] : g_st.hAsym[j];
                  compActiveToks[ci].insert(i);
                  compActiveToks[cj].insert(j);
                } else if (v < -0.5f) {
                  g_st.negIdx.push_back(rowOff + (size_t)j);
                  if (c.adaptScout) g_st.negMask[rowOff + (size_t)j] = 1u;
                }
              }
            }
            if (c.adaptCapPairs > 0) {
              g_st.adaptEffCap = c.adaptCapPairs;
            } else if (!g_st.posIdx.empty()) {
              std::vector<int> cCounts;
              for (const auto& kv : compActiveToks) cCounts.push_back((int)kv.second.size());
              std::sort(cCounts.begin(), cCounts.end(), std::greater<int>());
              int nMinor = 0;
              if (cCounts.size() >= 2) {
                for (size_t ci = 1; ci < cCounts.size(); ++ci) nMinor += cCounts[ci];
              } else if (!cCounts.empty()) {
                nMinor = std::max(1, cCounts[0] / 2);
              }
              g_st.adaptEffCap = std::max(16, 5 * nMinor);
            }
          }
          size_t logPosCnt = g_st.posIdx.size();
          size_t logNegCnt = g_st.negIdx.size();
          if (logPosCnt == 0 && logNegCnt == 0 && !(c.adaptRelease || c.adaptScout || needDiag)) {
            for (int i = 0; i < n; ++i) {
              const size_t rowOff = (size_t)i * (size_t)n;
              for (int j = i + 1; j < n; ++j) {
                const float v = __half2float(hBias2D[rowOff + (size_t)j]);
                if (v > 0.0f && (j - i) > 4) ++logPosCnt;
                else if (v < -0.5f) ++logNegCnt;
              }
            }
          }
          fprintf(stderr, "[STEER_BIAS2D] loaded %s (%zu bytes, n=%d, scale=%.3f, pass=%d:%d, diff=%d, adapt=%d mode=%s scout=%d pos=%zu cap=%d wsum=%.2f neg=%zu)\n",
                  c.bias2dBin.c_str(), expBytes, n, c.bias2dScale, c.bias2dPassLo, c.bias2dPassHi, c.bias2dDiff,
                  c.adaptRelease, c.adaptMode.c_str(), c.adaptScout, logPosCnt, g_st.adaptEffCap, g_st.posWSum, logNegCnt);
        } else {
          fprintf(stderr, "[STEER_BIAS2D] WARN: read failed for %s — ignoring\n", c.bias2dBin.c_str());
        }
      }
    }
  }

  fprintf(stderr,
          "[STEER_INIT] n=%d prot=%d lig=%d/%d masked=%d attract=%d ppRes=%d ppResB=%d where=%d ppWhere=%d repel=%.2f plTemp=%.2f(T=%.2f,D=%.2f) llTemp=%.2f llRepel=%.2f ppTemp=%.2f ppRepel=%.2f ppMinSep=%d ppXor=%d drop=%.2f top=%.2f maxStep=%d untilSig=%.2f autoSched=%d(tol=%.2f,min=%.2f) sdedit=%.2f/%d chiral=%d(eta=%.2f) atomTp=%d confNeut=%d(a=%.2f) headCap=%.2f coord=(ll:%d,vdw:%d,excl:%d) autoHinge=%d(opm=%.2f,tri=%.2f) funnel=%.2f seed=%llu\n",
          n, g_st.nProt, g_st.nLigand, g_st.nAnyLigand, g_st.nMasked, g_st.nAttract, g_st.nPpRes, g_st.nPpResB,
          c.where, effectivePpWhere(c), c.repel, c.plTemp, c.trunkPlTemp, c.diffPlTemp, c.llTemp, c.llRepel, c.ppTemp, c.ppRepel, c.ppMinSep, c.ppXor,
          c.plDrop, c.plTopSuppress, c.diffMaxStep, c.untilSigma, c.autoSched, c.autoTol, c.autoMinSigma,
          c.sdeditSigma, c.sdeditStop, c.chiralFix, c.chiralEta, c.atomTp, c.confNeutral, c.confAlpha, c.headCap,
          c.coordLl, c.coordVdw, c.coordExclOn ? 1 : 0, c.autoHinge, c.opmGamma, c.trimulGamma, c.funnelSigma,
          (unsigned long long)seed);
}

void steer_init_chiral(int tokens, int dense, const float* refPos, const float* refMask,
                       const int* refElement, const int* refSpaceUid, const int* isLigand,
                       cudaStream_t stream) {
  const auto& c = cfg();
  g_st.chiralCount = 0;
  g_st.chiralActiveCount = 0;
  g_st.chiralAtoms = tokens * dense;
  if (!c.chiralFix || tokens <= 0 || dense <= 0 || !refPos || !refMask || !refElement || !refSpaceUid || !isLigand) return;

  const size_t atoms = (size_t)tokens * (size_t)dense;
  // Collect heavy ligand atoms grouped by refSpaceUid
  std::vector<int> ligAtoms;
  for (int t = 0; t < tokens; ++t) {
    if (!isLigand[t]) continue;
    for (int s = 0; s < dense; ++s) {
      const int a = t * dense + s;
      if (refMask[a] > 0.5f && refElement[a] > 1) ligAtoms.push_back(a);
    }
  }
  if (ligAtoms.size() < 4) return;

  // Group indices into unique refSpaceUids
  std::vector<int> uids;
  for (int a : ligAtoms) {
    int u = refSpaceUid[a];
    if (std::find(uids.begin(), uids.end(), u) == uids.end()) uids.push_back(u);
  }

  std::vector<int> centers;
  std::vector<float> angles;
  std::vector<int> reflectCorners;
  int nTetraCenters = 0;

  for (int uid : uids) {
    std::vector<int> group;
    for (int a : ligAtoms) if (refSpaceUid[a] == uid) group.push_back(a);
    const int m = (int)group.size();
    if (m < 4) continue;

    // Infer covalent adjacency from batch.refPos
    std::vector<std::vector<std::pair<float, int>>> adj(m);
    for (int i = 0; i < m; ++i) {
      const int ai = group[i];
      const float ri = covRadiusA(refElement[ai]);
      for (int j = i + 1; j < m; ++j) {
        const int aj = group[j];
        const float dx = refPos[(size_t)ai * 3 + 0] - refPos[(size_t)aj * 3 + 0];
        const float dy = refPos[(size_t)ai * 3 + 1] - refPos[(size_t)aj * 3 + 1];
        const float dz = refPos[(size_t)ai * 3 + 2] - refPos[(size_t)aj * 3 + 2];
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        const float cut = ri + covRadiusA(refElement[aj]) + 0.45f;
        if (d > 0.4f && d < cut) {
          adj[i].push_back({d, j});
          adj[j].push_back({d, i});
        }
      }
    }
    for (int i = 0; i < m; ++i) {
      std::sort(adj[i].begin(), adj[i].end());
      if (adj[i].size() > 4) adj[i].resize(4);
    }

    for (int i = 0; i < m; ++i) {
      const int deg = (int)adj[i].size();
      if (deg != 3 && deg != 4) continue;
      const int ac = group[i];
      const int elc = refElement[ac];
      // Exclude transition metals (Z >= 21, e.g. Fe in SF4) and centers bonded to transition metals
      if (elc >= 21) continue;
      bool hasMetalNb = false;
      for (const auto& p : adj[i]) if (refElement[group[p.second]] >= 21) { hasMetalNb = true; break; }
      if (hasMetalNb) continue;
      // Exclude P/S with >= 2 oxygens (achiral phosphate/sulfone/sulfonamide)
      if (elc == 15 || elc == 16) {
        int nO = 0;
        for (const auto& p : adj[i]) if (refElement[group[p.second]] == 8) ++nO;
        if (nO >= 2) continue;
      }
      // Exclude centers with >= 2 identical-element terminal (deg==1) neighbors (e.g. isopropyl, t-butyl, CF3)
      bool hasDupTerm = false;
      for (int a = 0; a < deg && !hasDupTerm; ++a) {
        const int u = adj[i][a].second;
        if (adj[u].size() != 1) continue;
        for (int b = a + 1; b < deg; ++b) {
          const int v = adj[i][b].second;
          if (adj[v].size() == 1 && refElement[group[u]] == refElement[group[v]]) {
            hasDupTerm = true;
            break;
          }
        }
      }
      if (hasDupTerm) continue;

      struct LocalQ { int q0, q1, q2, q3; float ideal; int rc; };
      std::vector<LocalQ> centerQs;
      for (int a = 0; a < deg; ++a) {
        for (int b = a + 1; b < deg; ++b) {
          for (int d = b + 1; d < deg; ++d) {
            const int q0 = ac;
            const int q1 = group[adj[i][a].second];
            const int q2 = group[adj[i][b].second];
            const int q3 = group[adj[i][d].second];
            double b0[3], b1[3], b2[3];
            for (int k = 0; k < 3; ++k) {
              b0[k] = (double)refPos[(size_t)q0 * 3 + k] - (double)refPos[(size_t)q1 * 3 + k];
              b1[k] = (double)refPos[(size_t)q2 * 3 + k] - (double)refPos[(size_t)q1 * 3 + k];
              b2[k] = (double)refPos[(size_t)q3 * 3 + k] - (double)refPos[(size_t)q2 * 3 + k];
            }
            const double ideal = improperDihedralHost(b0, b1, b2);
            if (std::fabs(std::sin(ideal)) > 0.25) {
              int rc = 0; // default: reflect center q0 across {q1,q2,q3}
              if (adj[adj[i][a].second].size() == 1) rc = 1;
              else if (adj[adj[i][b].second].size() == 1) rc = 2;
              else if (adj[adj[i][d].second].size() == 1) rc = 3;
              centerQs.push_back({q0, q1, q2, q3, (float)ideal, rc});
            }
          }
        }
      }
      if (!centerQs.empty()) {
        int bestIdx = -1;
        for (int qi = 0; qi < (int)centerQs.size(); ++qi) {
          if (centerQs[qi].rc > 0) { bestIdx = qi; break; }
        }
        if (bestIdx < 0 && deg == 3) bestIdx = 0;
        for (int qi = 0; qi < (int)centerQs.size(); ++qi) {
          centers.push_back(centerQs[qi].q0);
          centers.push_back(centerQs[qi].q1);
          centers.push_back(centerQs[qi].q2);
          centers.push_back(centerQs[qi].q3);
          angles.push_back(centerQs[qi].ideal);
          reflectCorners.push_back(qi == bestIdx ? centerQs[qi].rc : -1);
        }
        ++nTetraCenters;
      }
    }
  }

  const int count = (int)angles.size();
  if (count == 0) {
    fprintf(stderr, "[STEER_CHIRAL_INIT] ligAtoms=%zu tetraCenters=0 quartets=0\n", ligAtoms.size());
    return;
  }

  std::vector<int> offsets(atoms + 1, 0), entries((size_t)count * 4), active;
  for (int i = 0; i < count * 4; ++i) offsets[centers[i] + 1]++;
  for (size_t a = 0; a < atoms; ++a) offsets[a + 1] += offsets[a];
  std::vector<int> fill(offsets.begin(), offsets.end() - 1);
  for (int i = 0; i < count * 4; ++i) entries[fill[centers[i]]++] = i;
  for (size_t a = 0; a < atoms; ++a) if (offsets[a] < offsets[a + 1]) active.push_back((int)a);

  if (g_st.dChiralCenters) cudaFree(g_st.dChiralCenters);
  if (g_st.dChiralAngles) cudaFree(g_st.dChiralAngles);
  if (g_st.dChiralReflectCorner) cudaFree(g_st.dChiralReflectCorner);
  if (g_st.dChiralOffsets) cudaFree(g_st.dChiralOffsets);
  if (g_st.dChiralEntries) cudaFree(g_st.dChiralEntries);
  if (g_st.dChiralActive) cudaFree(g_st.dChiralActive);

  cudaMalloc(&g_st.dChiralCenters, centers.size() * sizeof(int));
  cudaMalloc(&g_st.dChiralAngles, angles.size() * sizeof(float));
  cudaMalloc(&g_st.dChiralReflectCorner, reflectCorners.size() * sizeof(int));
  cudaMalloc(&g_st.dChiralOffsets, offsets.size() * sizeof(int));
  cudaMalloc(&g_st.dChiralEntries, entries.size() * sizeof(int));
  cudaMalloc(&g_st.dChiralActive, active.size() * sizeof(int));

  cudaMemcpyAsync(g_st.dChiralCenters, centers.data(), centers.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dChiralAngles, angles.data(), angles.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dChiralReflectCorner, reflectCorners.data(), reflectCorners.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dChiralOffsets, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dChiralEntries, entries.data(), entries.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(g_st.dChiralActive, active.data(), active.size() * sizeof(int), cudaMemcpyHostToDevice, stream);

  g_st.chiralCount = count;
  g_st.chiralActiveCount = (int)active.size();

  fprintf(stderr, "[STEER_CHIRAL_INIT] ligAtoms=%zu tetraCenters=%d quartets=%d activeAtoms=%d eta=%.3f maxDisp=%.2f window=[%.2f,%.2f]\n",
          ligAtoms.size(), nTetraCenters, count, g_st.chiralActiveCount, c.chiralEta, c.chiralMaxDisp, c.chiralLo, c.chiralHi);
}

void steer_apply_chiral_proj(const float* dIn, float* dOut, float tHat, size_t atoms, int ns,
                             cudaStream_t stream) {
  if (dOut != dIn && dIn && dOut) {
    cudaMemcpyAsync(dOut, dIn, atoms * (size_t)ns * 3u * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  }
  const auto& c = cfg();
  if (!c.chiralFix || !dIn || !dOut || g_st.chiralActiveCount <= 0 || atoms != (size_t)g_st.chiralAtoms) return;
  if (tHat > g_st.lastChiralTHat + 1.0f) g_st.chiralReflectMask = 0;
  const bool cross4A  = (g_st.lastChiralTHat > 4.0f && tHat <= 4.0f && (g_st.chiralReflectMask & 1u) == 0u);
  const bool cross12A = (g_st.lastChiralTHat > 1.2f && tHat <= 1.2f && (g_st.chiralReflectMask & 2u) == 0u);
  g_st.lastChiralTHat = tHat;
  const float* projIn = dIn;
  if ((cross4A || cross12A) && g_st.chiralCount > 0 && g_st.dChiralReflectCorner) {
    steerChiralReflectK<<<(unsigned)ns, 32, 0, stream>>>(
        dOut, g_st.dChiralCenters, g_st.dChiralAngles, g_st.dChiralReflectCorner,
        g_st.chiralCount, atoms, ns);
    if (cross4A) g_st.chiralReflectMask |= 1u;
    if (cross12A) g_st.chiralReflectMask |= 2u;
    projIn = dOut;
    ++g_st.chiralCalls;
  }
  if (tHat < c.chiralLo || tHat > c.chiralHi) return;
  const size_t threads = (size_t)g_st.chiralActiveCount * (size_t)ns * 4u;
  const unsigned grid = (unsigned)((threads + 127u) / 128u);
  steerChiralProjK<<<grid, 128, 0, stream>>>(
      projIn, dOut, g_st.dChiralCenters, g_st.dChiralAngles, g_st.dChiralOffsets,
      g_st.dChiralEntries, g_st.dChiralActive, g_st.chiralActiveCount, atoms, ns,
      c.chiralEta, c.chiralMaxDisp);
  ++g_st.chiralCalls;
}

void steer_apply_atom_tp(float* tp, int n, int Cp, cudaStream_t stream) {
  const auto& c = cfg();
  if (!steer_atom_tp_enabled() || !tp || !g_st.dRole || !g_st.dResPos || n != g_st.n || Cp <= 0) return;

  const bool plActive = ((c.where & 2) != 0 && hasAnyPlOp(c) && g_st.nLigand > 0);
  const bool llActive = ((c.where & 2) != 0 && hasAnyLlOp(c) && g_st.nLigand > 0 && g_st.nAnyLigand > 1);
  const bool ppActive = ((effectivePpWhere(c) & 2) != 0 && hasAnyPpOp(c) && g_st.nProt > 0 &&
                         (g_st.nLigand == 0 || fabsf(c.ppTemp - 1.0f) > 1e-5f || (!c.ppResSpec.empty() && c.ppRepel != 0.0f)));
  if (!plActive && !llActive && !ppActive) return;

  const size_t totElems = (size_t)n * (size_t)n * (size_t)Cp;
  if (steer_needs_clean_backup()) {
    if (totElems > g_st.dCleanTpCap) {
      if (g_st.dCleanTp) cudaFree(g_st.dCleanTp);
      cudaMalloc(&g_st.dCleanTp, totElems * sizeof(float));
      g_st.dCleanTpCap = totElems;
    }
    cudaMemcpyAsync(g_st.dCleanTp, tp, totElems * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    g_st.cleanTpSaved = true;
  }

  const float effDiffPlTemp = (c.diffPlTemp > 0.0f) ? c.diffPlTemp : c.plTemp;
  const float invTemp = (fabsf(effDiffPlTemp - 1.0f) > 1e-5f && effDiffPlTemp > 0.0f) ? (1.0f / effDiffPlTemp) : 1.0f;
  const float llInvTemp = (fabsf(c.llTemp - 1.0f) > 1e-5f && c.llTemp > 0.0f) ? (1.0f / c.llTemp) : 1.0f;
  const float ppInvTemp = (fabsf(c.ppTemp - 1.0f) > 1e-5f && c.ppTemp > 0.0f) ? (1.0f / c.ppTemp) : 1.0f;
  const int hasMaskRepel = (!c.maskResSpec.empty() && c.repel != 0.0f) ? 1 : 0;
  const int hasLlRepel = (c.llRepel != 0.0f) ? 1 : 0;
  const int hasPpRepel = (!c.ppResSpec.empty() && c.ppRepel != 0.0f) ? 1 : 0;
  const int effPpXor = g_st.autoHingeDone ? 1 : c.ppXor;
  const int ppApplyGlobalTemp = g_st.autoHingeDone ? 0 : (c.ppResSpec.empty() ? 1 : c.ppGlobalTemp);
  const int hasPpResB = c.ppResBSpec.empty() ? 0 : 1;

  const unsigned grid = (unsigned)((totElems + 255u) / 256u);
  steerAtomTpK<<<grid, 256, 0, stream>>>(
      tp, g_st.dRole, g_st.dResPos, g_st.hasIntraGuard ? g_st.dIntraGuard : nullptr, n, Cp,
      plActive ? 1 : 0, invTemp, hasMaskRepel,
      llActive ? 1 : 0, llInvTemp, hasLlRepel,
      ppActive ? 1 : 0, ppInvTemp, hasPpRepel,
      c.ppMinSep, effPpXor, ppApplyGlobalTemp, hasPpResB, c.ppSameChainOnly);
  ++g_st.atomTpCalls;
}

void steer_set_recycle(int passIdx, int /*totalPasses*/, uint64_t seed, cudaStream_t stream) {
  g_st.passIdx = passIdx;
  g_st.foldSeed = seed;
  if (passIdx == 0) {
    const auto& c = cfg();
    g_cfg.bias2dPassHi = c.bias2dPassHiOrig;
    g_st.adaptReleased = false;
    g_st.adaptReleasePass = -1;
    g_st.adaptStopNow = false;
    g_st.adaptAborted = false;
    g_st.adaptRevertAction = 0;
    g_st.adaptReleaseMSeed = 0.0f;
    g_st.adaptMSeedHist.clear();
    g_st.adaptMSeedBarHist.clear();
    g_st.adaptDpHist.clear();
    g_st.adaptPrevCp.clear();
    g_st.diagPasses.clear();
    g_st.diagKf0.clear();
    g_st.diagKfPStar.clear();
    g_st.diagKfRStop.clear();
    g_st.diagStopReason.clear();
    g_st.diagWritten = false;
    if (g_st.dBias2dPassHi) {
      int hi = g_cfg.bias2dPassHi;
      cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
    }
  }
  if (g_st.dPassIdx) {
    cudaMemcpyAsync(g_st.dPassIdx, &passIdx, sizeof(int), cudaMemcpyHostToDevice, stream);
  }
}

void steer_set_batch_seed(uint64_t seed) {
  g_st.batchSeed = seed;
  g_st.lastChiralTHat = 1e9f;
  g_st.chiralReflectMask = 0;
}

void steer_randomize_sp_masks(uint32_t* spBuf, int n, int heads, int itemKind,
                              int spDiag, uint32_t shKey, uint32_t shAll,
                              int spSlot, cudaStream_t stream) {
  const int rSeed = cfg().spRandSeed;
  if (rSeed == 0 || !spBuf || n <= 0 || heads <= 0) return;
  const int g8Cnt = (n + 7) / 8;
  const uint32_t seedMix = (uint32_t)rSeed * 0x9e3779b1u ^ (uint32_t)(g_st.foldSeed & 0xffffffffull);
  steerRandSpMasksK<<<dim3((unsigned)g8Cnt, (unsigned)heads), 256, 0, stream>>>(
      spBuf, g_st.dPassIdx, n, heads, itemKind, spDiag, shKey, shAll, spSlot, seedMix);
  ++g_st.randCalls;
}

void steer_audit_sp_mass(const void* qPtr, const void* kPtr,
                         const half* rawBias, int biasD0, int biasD1, bool biasT,
                         int qLayout, int kStrideInfo, const uint32_t* spBuf,
                         int n, int heads, float scale, bool is8, bool isReuse,
                         cudaStream_t stream) {
  const auto& c = cfg();
  if (c.spAudit <= 0 || !g_st.dAudit || !qPtr || !kPtr || !spBuf || n <= 0 || heads <= 0) return;
  const int kT = kStrideInfo >> 4;
  const int kvRg4 = ((n + 3) & ~3) >> 2;
  const int rgStep = c.spAuditRgStep;
  const int nAudRg = (kvRg4 + rgStep - 1) / rgStep;
  const int nAudRows = nAudRg * 4;
  AuditBucket* bkt = &g_st.dAudit->b[isReuse ? 1 : 0];
  steerAuditSpMassK<<<dim3((unsigned)nAudRows, (unsigned)heads), 256, 0, stream>>>(
      static_cast<const uint8_t*>(qPtr),
      static_cast<const uint8_t*>(kPtr),
      rawBias, spBuf, bkt,
      n, heads, biasD0, biasD1, biasT ? 1 : 0,
      qLayout, kT, kvRg4, scale * kLog2E,
      is8 ? 1 : 0, rgStep);
}

void steer_trunk_triattn_bias(half* bias, int heads, int n, int stride, bool biasIsTrans,
                              const char* pre, bool tr, cudaStream_t stream) {
  const auto& c = cfg();
  if (!steer_trunk_enabled() || !bias || !g_st.dRole || !g_st.dResPos || n != g_st.n) return;
  if (c.cleanConf && pre && strncmp(pre, "confidence.", 11) == 0) return;
  const int effMaxPass = c.trunkMaxPass;
  const int effBlkLo = c.trunkBlkLo;
  const int effBlkHi = c.trunkBlkHi;
  if (pre) {
    const char* bp = strstr(pre, "pairformerBlocks.");
    int blkIdx = -1;
    if (bp) blkIdx = atoi(bp + 17);
    else if ((bp = strstr(pre, "blocks."))) blkIdx = atoi(bp + 7);
    if (blkIdx >= 0 && (blkIdx < effBlkLo || blkIdx >= effBlkHi)) return;
  }

  const bool plActive = ((c.where & 1) != 0 && hasAnyPlOpTrunk(c) && g_st.nLigand > 0);
  const bool llActive = ((c.where & 1) != 0 && hasAnyLlOp(c) && g_st.nLigand > 0 && g_st.nAnyLigand > 1);
  const bool ppActive = ((effectivePpWhere(c) & 1) != 0 && hasAnyPpOp(c) && g_st.nProt > 0 &&
                         (g_st.nLigand == 0 || fabsf(c.ppTemp - 1.0f) > 1e-5f || (!c.ppResSpec.empty() && c.ppRepel != 0.0f) || c.ppDrop > 0.0f || g_st.nPpInert > 0 || g_st.nAttract > 0));
  const bool bias2dActive = (g_st.hasPairBias2D && g_st.dPairBias2D != nullptr && (c.where == 0 || (c.where & 1) != 0));
  if (!plActive && !llActive && !ppActive && !bias2dActive) return;

  const size_t total = (size_t)heads * (size_t)n * (size_t)n;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  const float effTrunkPlTemp = (c.trunkPlTemp > 0.0f) ? c.trunkPlTemp : c.plTemp;
  const float invTemp = (fabsf(effTrunkPlTemp - 1.0f) > 1e-5f && effTrunkPlTemp > 0.0f) ? (1.0f / effTrunkPlTemp) : 1.0f;
  const float llInvTemp = (fabsf(c.llTemp - 1.0f) > 1e-5f && c.llTemp > 0.0f) ? (1.0f / c.llTemp) : 1.0f;
  const float ppInvTemp = (fabsf(c.ppTemp - 1.0f) > 1e-5f && c.ppTemp > 0.0f) ? (1.0f / c.ppTemp) : 1.0f;
  const int effPpXor = g_st.autoHingeDone ? 1 : c.ppXor;
  const int ppApplyGlobalTemp = g_st.autoHingeDone ? 0 : (c.ppResSpec.empty() ? 1 : c.ppGlobalTemp);
  const int hasPpResB = (!c.ppResBSpec.empty() || g_st.nPpResB > 0) ? 1 : 0;
  const uint32_t seedHash = (uint32_t)(g_st.foldSeed ^ (g_st.foldSeed >> 32) ^ 0x517cc1b7u);
  const uint32_t blockHash = fnv1a32(pre) ^ (tr ? 0xa5a55a5au : 0u);

  const float* headScaleDev = nullptr;
  const bool useTrunkHeadCap = (c.headCap > 0.0f) &&
                               ((plActive && invTemp < 0.9999f) || (!plActive && ppActive && ppInvTemp < 0.9999f));
  if (useTrunkHeadCap) {
    ensureHeadScaleDev(heads);
    const float minInvT = plActive ? invTemp : ppInvTemp;
    steerHeadPeakednessK<<<(unsigned)heads, 256, 0, stream>>>(
        bias, g_st.dRole, g_st.dResPos,
        heads, n, stride, biasIsTrans ? 1 : 0,
        plActive ? 1 : 0, c.ppMinSep, effPpXor, ppApplyGlobalTemp, hasPpResB,
        c.headCap, g_st.dHeadScale, g_st.dHeadKappa);
    steerRankHeadScaleK<<<1, 32, 0, stream>>>(g_st.dHeadKappa, g_st.dHeadScale, heads, c.headCap, minInvT);
    headScaleDev = g_st.dHeadScale;
  }

  steerTrunkBiasK<<<grid, 256, 0, stream>>>(
      bias, g_st.dRole, g_st.dResPos, g_st.dPassIdx, g_st.dHasPpResB, headScaleDev,
      g_st.hasIntraGuard ? g_st.dIntraGuard : nullptr,
      heads, n, stride, biasIsTrans ? 1 : 0, effMaxPass,
      plActive ? 1 : 0, c.repel * kLog2E, c.attract * kLog2E, invTemp,
      c.plDrop, c.plDropPen * kLog2E, c.patchSize,
      llActive ? 1 : 0, llInvTemp, c.llRepel * kLog2E,
      ppActive ? 1 : 0, ppInvTemp, c.ppRepel * kLog2E,
      c.ppMinSep, effPpXor, ppApplyGlobalTemp, c.ppSameChainOnly,
      g_st.dCompId, c.compSpec.empty() ? 0 : 1, c.ppDrop, c.ppDropPen * kLog2E, c.dropPerBlock,
      seedHash, blockHash,
      bias2dActive ? g_st.dPairBias2D : nullptr, c.bias2dScale, c.bias2dPassLo, c.bias2dPassHi,
      g_st.dBias2dPassHi);
  ++g_st.trunkCalls;
}

void steer_prepare_diffusion_bias(half* const* biasHalf, int nblocks, int heads, int n,
                                  int stride, cudaStream_t stream) {
  const auto& c = cfg();
  if (!steer_diff_enabled() || !biasHalf || !g_st.dRole || !g_st.dResPos || n != g_st.n || nblocks <= 0) return;

  const bool plActive = ((c.where & 2) != 0 && hasAnyPlOpDiff(c) && g_st.nLigand > 0);
  const bool llActive = ((c.where & 2) != 0 && hasAnyLlOp(c) && g_st.nLigand > 0 && g_st.nAnyLigand > 1);
  const bool ppActive = ((effectivePpWhere(c) & 2) != 0 && hasAnyPpOp(c) && g_st.nProt > 0 &&
                         (g_st.nLigand == 0 || fabsf(c.ppTemp - 1.0f) > 1e-5f ||
                          (!c.ppResSpec.empty() && c.ppRepel != 0.0f) || c.ppTopSuppress > 0.0f || g_st.nAttract > 0));
  const bool bias2dDiffActive = (g_st.hasPairBias2D && g_st.dPairBias2D != nullptr && c.bias2dDiff != 0);
  if (!plActive && !llActive && !ppActive && !bias2dDiffActive) return;

  const size_t blkElems = (size_t)heads * (size_t)n * (size_t)stride;
  const size_t totElems = (size_t)nblocks * blkElems;

  // Save clean unperturbed TCACHE.biasHalf if annealing, physical-sigma, auto-sched, or SDEdit polish restore is requested
  if (steer_needs_clean_backup()) {
    if (totElems > g_st.dCleanBiasCap) {
      if (g_st.dCleanBiasHalf) cudaFree(g_st.dCleanBiasHalf);
      cudaMalloc(&g_st.dCleanBiasHalf, totElems * sizeof(half));
      g_st.dCleanBiasCap = totElems;
    }
    for (int b = 0; b < nblocks; ++b) {
      if (!biasHalf[b]) continue;
      cudaMemcpyAsync(g_st.dCleanBiasHalf + (size_t)b * blkElems, biasHalf[b],
                      blkElems * sizeof(half), cudaMemcpyDeviceToDevice, stream);
    }
    g_st.cleanSaved = true;
  }

  const int effPpXor = g_st.autoHingeDone ? 1 : c.ppXor;
  const int ppApplyGlobalTemp = g_st.autoHingeDone ? 0 : (c.ppResSpec.empty() ? 1 : c.ppGlobalTemp);
  const int hasPpResB = (!c.ppResBSpec.empty() || g_st.nPpResB > 0) ? 1 : 0;

  // ToMA-Inverse crossChainMax24K Focal-Anchor Suppression (PL + cross-chain PP)
  float topCapValLog2 = 0.0f;
  float ppTopCapValLog2 = 0.0f;
  const uint8_t* autoMaskDev = nullptr;
  const bool doPlTop = (plActive && c.plTopSuppress > 0.0f && c.plTopSuppress < 1.0f && g_st.nProt > 0);
  const bool doPpTop = (ppActive && c.ppTopSuppress > 0.0f && c.ppTopSuppress < 1.0f && g_st.nProt > 0);
  if (doPlTop || doPpTop) {
    if (n > g_st.dResScoresCap) {
      if (g_st.dResScoresU32) cudaFree(g_st.dResScoresU32);
      if (g_st.dAutoMask) cudaFree(g_st.dAutoMask);
      cudaMalloc(&g_st.dResScoresU32, (size_t)n * sizeof(uint32_t));
      cudaMalloc(&g_st.dAutoMask, (size_t)n * sizeof(uint8_t));
      g_st.dResScoresCap = n;
      g_st.dAutoMaskCap = n;
    }
    std::vector<uint8_t> hAuto(n, 0);
    const uint32_t negInfU32 = floatToOrderedUintHost(-1e30f);
    std::vector<uint32_t> initU32(n, negInfU32);

    auto runMaxScore = [&](int modePp, float frac, uint8_t maskBit, float& outCapVal, const char* tag) {
      cudaMemcpyAsync(g_st.dResScoresU32, initU32.data(), (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
      for (int b = 0; b < nblocks; ++b) {
        if (!biasHalf[b]) continue;
        steerScoreProtResiduesK<<<(unsigned)n, 256, 0, stream>>>(
            biasHalf[b], g_st.dRole, g_st.dResPos, g_st.dResScoresU32,
            heads, n, stride, modePp, effPpXor, g_st.nPpRes > 0 ? 1 : 0);
      }
      std::vector<uint32_t> hU32(n, negInfU32);
      cudaStreamSynchronize(stream);
      cudaMemcpy(hU32.data(), g_st.dResScoresU32, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost);

      std::vector<std::pair<float, int>> protList;
      protList.reserve(g_st.nProt);
      for (int i = 0; i < n; ++i) {
        if ((g_st.hRole[i] & 16u) == 0u) {
          float sc = orderedUintToFloat(hU32[i]);
          if (sc > -1e20f) protList.push_back({sc, i});
        }
      }
      if (protList.empty()) return;
      std::sort(protList.begin(), protList.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      const int kTop = std::max(1, std::min((int)protList.size(), (int)ceilf(frac * (float)protList.size())));
      outCapVal = (kTop < (int)protList.size()) ? protList[kTop].first : protList.back().first;
      for (int k = 0; k < kTop; ++k) hAuto[protList[k].second] |= maskBit;

      fprintf(stderr, "[STEER_%s_SUPPRESS] seed=%llu top_k=%d/%zu q_cut_log2=%.3f top5_res=",
              tag, (unsigned long long)g_st.batchSeed, kTop, protList.size(), outCapVal);
      for (int k = 0; k < std::min(5, kTop); ++k) {
        int tok = protList[k].second;
        fprintf(stderr, "%s%d(%.2f)", k ? "," : "", g_st.hResIdx[tok], protList[k].first);
      }
      fprintf(stderr, "\n");
    };

    if (doPlTop) runMaxScore(0, c.plTopSuppress, 1u, topCapValLog2, "PL_TOP");
    if (doPpTop) runMaxScore(1, c.ppTopSuppress, 2u, ppTopCapValLog2, "PP_TOP");
    cudaMemcpyAsync(g_st.dAutoMask, hAuto.data(), (size_t)n * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
    autoMaskDev = g_st.dAutoMask;
  }

  const size_t total = (size_t)heads * (size_t)n * (size_t)n;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  const float effDiffPlTemp = (c.diffPlTemp > 0.0f) ? c.diffPlTemp : c.plTemp;
  const float invTemp = (fabsf(effDiffPlTemp - 1.0f) > 1e-5f && effDiffPlTemp > 0.0f) ? (1.0f / effDiffPlTemp) : 1.0f;
  const float llInvTemp = (fabsf(c.llTemp - 1.0f) > 1e-5f && c.llTemp > 0.0f) ? (1.0f / c.llTemp) : 1.0f;
  const float ppInvTemp = (fabsf(c.ppTemp - 1.0f) > 1e-5f && c.ppTemp > 0.0f) ? (1.0f / c.ppTemp) : 1.0f;
  const uint32_t seedHash = (uint32_t)(g_st.batchSeed ^ (g_st.batchSeed >> 32) ^ 0x6c8e9cf5u);

  const bool doSkipB78 = (c.skipDiffB78 >= 0) ? (c.skipDiffB78 != 0) : (ppActive || g_st.nChains > 1);
  const bool useHeadCap = (c.headCap > 0.0f) &&
                          ((plActive && invTemp < 0.9999f) || (!plActive && ppActive && ppInvTemp < 0.9999f));
  if (useHeadCap) {
    ensureHeadScaleDev(nblocks * heads);
    const float minInvT = plActive ? invTemp : ppInvTemp;
    for (int b = 0; b < nblocks; ++b) {
      if (!biasHalf[b]) continue;
      steerHeadPeakednessK<<<(unsigned)heads, 256, 0, stream>>>(
          biasHalf[b], g_st.dRole, g_st.dResPos,
          heads, n, stride, 0,
          plActive ? 1 : 0, c.ppMinSep, effPpXor, ppApplyGlobalTemp, hasPpResB,
          c.headCap, g_st.dHeadScale + b * heads, g_st.dHeadKappa + b * heads);
      steerRankHeadScaleK<<<1, 32, 0, stream>>>(
          g_st.dHeadKappa + b * heads, g_st.dHeadScale + b * heads, heads, c.headCap, minInvT);
    }
    if (g_st.diffPrepCalls == 0) {
      std::vector<float> hSc(nblocks * heads, 1.0f), hKp(nblocks * heads, 0.0f);
      cudaStreamSynchronize(stream);
      cudaMemcpy(hSc.data(), g_st.dHeadScale, hSc.size() * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(hKp.data(), g_st.dHeadKappa, hKp.size() * sizeof(float), cudaMemcpyDeviceToHost);
      int nSoft = 0;
      float minSc = 1.0f, maxKp = 0.0f;
      for (size_t k = 0; k < hSc.size(); ++k) {
        if (hSc[k] < 0.9999f) ++nSoft;
        if (hSc[k] < minSc) minSc = hSc[k];
        if (hKp[k] > maxKp) maxKp = hKp[k];
      }
      fprintf(stderr, "[STEER_HEAD_CAP] cap=%.2f softened=%d/%zu min_scale=%.3f max_kappa=%.2f\n",
              c.headCap, nSoft, hSc.size(), minSc, maxKp);
    }
  }

  for (int b = 0; b < nblocks; ++b) {
    if (!biasHalf[b]) continue;
    if (c.skipDiffB0 && b == 0) continue;
    if (doSkipB78 && (b == 7 || b == 8)) continue;
    const float* hsPtr = useHeadCap ? (g_st.dHeadScale + b * heads) : nullptr;
    steerDiffBiasK<<<grid, 256, 0, stream>>>(
        biasHalf[b], g_st.dRole, g_st.dResPos, autoMaskDev, hsPtr,
        g_st.hasIntraGuard ? g_st.dIntraGuard : nullptr,
        heads, n, stride, b,
        plActive ? 1 : 0, c.repel * kLog2E, c.attract * kLog2E, invTemp,
        c.plDrop, c.plDropPen * kLog2E, c.dropPerBlock, c.patchSize,
        c.plTopCap, topCapValLog2, ppTopCapValLog2, c.plTopPen * kLog2E,
        llActive ? 1 : 0, llInvTemp, c.llRepel * kLog2E,
        ppActive ? 1 : 0, ppInvTemp, c.ppRepel * kLog2E,
        c.ppMinSep, effPpXor, ppApplyGlobalTemp, (g_st.nPpRes > 0 ? 1 : 0), hasPpResB, c.ppSameChainOnly,
        g_st.dCompId, c.compSpec.empty() ? 0 : 1,
        seedHash,
        bias2dDiffActive ? g_st.dPairBias2D : nullptr, c.bias2dScale);
  }
  ++g_st.diffPrepCalls;
}

void steer_blend_clean_diffusion_bias(half* const* biasHalf, int nblocks, int heads, int n,
                                      int stride, float alphaClean, cudaStream_t stream) {
  if (!g_st.cleanSaved || !g_st.dCleanBiasHalf || !biasHalf || nblocks <= 0) return;
  const size_t blkElems = (size_t)heads * (size_t)n * (size_t)stride;
  if ((size_t)nblocks * blkElems > g_st.dCleanBiasCap) return;
  const unsigned grid = (unsigned)((blkElems + 255u) / 256u);
  for (int b = 0; b < nblocks; ++b) {
    if (!biasHalf[b]) continue;
    steerBlendHalfK<<<grid, 256, 0, stream>>>(
        biasHalf[b], g_st.dCleanBiasHalf + (size_t)b * blkElems, blkElems, alphaClean);
  }
}

void steer_restore_clean_diffusion_bias(half* const* biasHalf, int nblocks, int heads, int n,
                                        int stride, cudaStream_t stream) {
  if (!g_st.cleanSaved || !g_st.dCleanBiasHalf || !biasHalf || nblocks <= 0) return;
  const size_t blkElems = (size_t)heads * (size_t)n * (size_t)stride;
  if ((size_t)nblocks * blkElems > g_st.dCleanBiasCap) return;
  for (int b = 0; b < nblocks; ++b) {
    if (!biasHalf[b]) continue;
    cudaMemcpyAsync(biasHalf[b], g_st.dCleanBiasHalf + (size_t)b * blkElems,
                    blkElems * sizeof(half), cudaMemcpyDeviceToDevice, stream);
  }
  ++g_st.diffRestoreCalls;
}

void steer_finish_fold(cudaStream_t stream) {
  const auto& c = cfg();
  if (c.spAudit > 0 && g_st.dAudit) {
    AuditDeviceBuf hBuf{};
    cudaStreamSynchronize(stream);
    cudaMemcpy(&hBuf, g_st.dAudit, sizeof(AuditDeviceBuf), cudaMemcpyDeviceToHost);
    const char* names[2] = {"FRESH", "REUSED"};
    for (int bi = 0; bi < 2; ++bi) {
      const auto& b = hBuf.b[bi];
      if (b.count == 0) {
        fprintf(stderr, "[SP_AUDIT] bucket=%s queries=0\n", names[bi]);
        continue;
      }
      const double meanEps = ((double)b.sumEpsFixed * 1e-9) / (double)b.count;
      const double meanKeep = ((double)b.sumKeepFixed * 1e-9) / (double)b.count;
      const double f30 = 100.0 * (double)b.gt30 / (double)b.count;
      const double f50 = 100.0 * (double)b.gt50 / (double)b.count;
      const double f90 = 100.0 * (double)b.gt90 / (double)b.count;
      const double meanR0 = b.countR0 ? (((double)b.sumEpsR0Fixed * 1e-9) / (double)b.countR0) : 0.0;
      const double meanR123 = b.countR123 ? (((double)b.sumEpsR123Fixed * 1e-9) / (double)b.countR123) : 0.0;
      float maxEps = 0.0f;
      memcpy(&maxEps, &b.maxEpsBits, sizeof(float));
      auto quantilePct = [&](double q) -> double {
        const unsigned long long target = (unsigned long long)(q * (double)b.count);
        unsigned long long acc = 0;
        for (int k = 0; k <= 100; ++k) {
          acc += b.hist[k];
          if (acc >= target) return 0.01 * (double)k;
        }
        return 1.0;
      };
      fprintf(stderr,
              "[SP_AUDIT] bucket=%s queries=%llu avgKeepFrac=%.5f mean_eps=%.5f p50_eps=%.2f p95_eps=%.2f p99_eps=%.2f max_eps=%.5f gt30=%.3f%% gt50=%.3f%% gt90=%.3f%% r0_mean=%.5f r123_mean=%.5f\n",
              names[bi], b.count, meanKeep, meanEps,
              quantilePct(0.50), quantilePct(0.95), quantilePct(0.99),
              (double)maxEps, f30, f50, f90, meanR0, meanR123);
    }
  }
  if (g_st.dPairBias2D) {
    cudaFree(g_st.dPairBias2D);
    g_st.dPairBias2D = nullptr;
    g_st.dPairBias2DCap = 0;
    g_st.hasPairBias2D = false;
  }
  if (g_st.trunkCalls || g_st.diffPrepCalls || g_st.diffRestoreCalls || g_st.randCalls ||
      g_st.chiralCalls || g_st.atomTpCalls || g_st.coordCalls || g_st.funnelCalls ||
      g_st.opmDampCalls || g_st.triMulDampCalls) {
    fprintf(stderr, "[STEER_STATS] trunkCalls=%llu diffPrep=%llu diffRestore=%llu randCalls=%llu chiralCalls=%llu atomTpCalls=%llu coordCalls=%llu funnelCalls=%llu opmDamp=%llu triMulDamp=%llu\n",
            g_st.trunkCalls, g_st.diffPrepCalls, g_st.diffRestoreCalls, g_st.randCalls,
            g_st.chiralCalls, g_st.atomTpCalls, g_st.coordCalls, g_st.funnelCalls,
            g_st.opmDampCalls, g_st.triMulDampCalls);
  }
}

// ---------------------------------------------------------------------------
// Wave 2 Public Implementations
// ---------------------------------------------------------------------------
void steer_init_atoms(int tokens, int dense, const float* predMask, const int* refElement,
                      const int* atomNameChars, const int* asymId, const int* isLigand,
                      const int* residueIndex, cudaStream_t stream) {
  const auto& c = cfg();
  g_st.atomCount = tokens * dense;
  g_st.nProtHeavy = 0;
  g_st.nLigHeavy = 0;
  g_st.nSteeredAtoms = 0;
  g_st.nLigChains = 0;
  g_st.hAnchorSlots.clear();
  g_st.hAnchorRefXyz.clear();
  g_st.hMobileSlots.clear();
  g_st.hSteeredHost.clear();
  g_st.hasMobileRefCom = false;

  if (tokens <= 0 || dense <= 0 || !predMask || !refElement) return;

  const auto funnelAnchorAsyms = parseAsymSet(c.funnelAnchorSpec);
  const auto funnelMobileAsyms = parseAsymSet(c.funnelMobileSpec);

  std::vector<int> protHeavy, ligHeavy, ligHeavyAsym, steeredAtoms, mobileAtoms;
  std::map<int, std::vector<int>> ligByAsym;
  std::map<std::pair<int, int>, int> caSlotByAsymRes;
  std::vector<int> allAsyms;

  for (int t = 0; t < tokens; ++t) {
    const int asy = asymId ? asymId[t] : 1;
    const int res = residueIndex ? residueIndex[t] : (t + 1);
    const bool lig = (isLigand && isLigand[t] != 0);
    if (std::find(allAsyms.begin(), allAsyms.end(), asy) == allAsyms.end()) allAsyms.push_back(asy);
    const uint8_t role = (t < (int)g_st.hRole.size()) ? g_st.hRole[t] : 0;
    const bool isSteeredTok = (g_st.nLigand > 0) ? ((role & 3u) == 2u)
                              : (g_st.nPpRes > 0 ? ((role & 4u) != 0u) : true);
    for (int s = 0; s < dense; ++s) {
      const int a = t * dense + s;
      if (predMask[a] < 0.5f) continue;
      if (refElement[a] > 1) {
        if (lig) {
          if ((role & 3u) == 2u) {
            ligHeavy.push_back(a);
            ligHeavyAsym.push_back(asy);
            ligByAsym[asy].push_back(a);
          } else {
            protHeavy.push_back(a); // unsteered cofactor (HEM/MG/GDP) stays fixed steric partner!
          }
        } else {
          protHeavy.push_back(a);
        }
        if (isSteeredTok) steeredAtoms.push_back(a);
      }
      if (!lig && atomNameChars) {
        std::string nm;
        for (int k = 0; k < 4; ++k) {
          int ch = atomNameChars[(size_t)a * 4u + (size_t)k];
          if (ch > 0) nm += (char)(ch + 32);
        }
        if (nm == "CA") caSlotByAsymRes[{asy, res}] = a;
      }
    }
  }

  // Build mobile atom list for Rank #8 Funnel Probe
  const int defaultMobileAsym = (!allAsyms.empty()) ? allAsyms.back() : 1;
  for (int t = 0; t < tokens; ++t) {
    const int asy = asymId ? asymId[t] : 1;
    const uint8_t role = (t < (int)g_st.hRole.size()) ? g_st.hRole[t] : 0;
    bool isMob = false;
    if (!funnelMobileAsyms.empty()) {
      isMob = matchAsymSet(funnelMobileAsyms, asy);
    } else if (g_st.nLigand > 0) {
      isMob = ((role & 3u) == 2u);
    } else if (g_st.nPpRes > 0) {
      isMob = ((role & 4u) != 0u);
    } else {
      isMob = (asy == defaultMobileAsym);
    }
    if (!isMob) continue;
    for (int s = 0; s < dense; ++s) {
      const int a = t * dense + s;
      if (predMask[a] >= 0.5f) mobileAtoms.push_back(a);
    }
  }
  g_st.hMobileSlots = mobileAtoms;
  g_st.hSteeredHost = steeredAtoms;

  // Build ligand chain offsets for LL COM repulsion
  std::vector<int> chainOff, chainAtoms;
  chainOff.push_back(0);
  for (const auto& kv : ligByAsym) {
    for (int a : kv.second) chainAtoms.push_back(a);
    chainOff.push_back((int)chainAtoms.size());
  }

  auto uploadIntVec = [&](int*& dst, const std::vector<int>& v) {
    if (dst) { cudaFree(dst); dst = nullptr; }
    if (!v.empty()) {
      cudaMalloc(&dst, v.size() * sizeof(int));
      cudaMemcpyAsync(dst, v.data(), v.size() * sizeof(int), cudaMemcpyHostToDevice, stream);
    }
  };
  uploadIntVec(g_st.dProtHeavy, protHeavy);
  uploadIntVec(g_st.dLigHeavy, ligHeavy);
  uploadIntVec(g_st.dLigHeavyAsym, ligHeavyAsym);
  uploadIntVec(g_st.dSteeredAtoms, steeredAtoms);
  uploadIntVec(g_st.dLigChainOff, chainOff);
  uploadIntVec(g_st.dLigChainAtoms, chainAtoms);

  g_st.nProtHeavy = (int)protHeavy.size();
  g_st.nLigHeavy = (int)ligHeavy.size();
  g_st.nSteeredAtoms = (int)steeredAtoms.size();
  g_st.nLigChains = (int)ligByAsym.size();

  // Cross-chain PPI / Ab-Ag heavy atoms for COORD_VDW when nLigHeavy == 0 && nChains >= 2
  std::vector<int> ppiMobHeavy, ppiAncHeavy;
  if (g_st.nLigHeavy == 0 && g_st.nChains >= 2) {
    std::set<int> mobAsyms;
    if (g_st.nPpRes > 0 || g_st.nPpInert > 0) {
      for (int t = 0; t < tokens; ++t) {
        const uint8_t role = (t < (int)g_st.hRole.size()) ? g_st.hRole[t] : 0;
        if ((role & (4u | 32u)) != 0u) mobAsyms.insert(asymId ? asymId[t] : 1);
      }
    } else {
      std::map<int, int> polyCnt;
      for (int t = 0; t < tokens; ++t) {
        if (!(isLigand && isLigand[t] != 0)) polyCnt[asymId ? asymId[t] : 1]++;
      }
      int bestA = -1, bestC = 1000000000;
      for (const auto& kv : polyCnt) {
        if (kv.second < bestC) { bestC = kv.second; bestA = kv.first; }
      }
      if (bestA >= 0) mobAsyms.insert(bestA);
    }
    for (int t = 0; t < tokens; ++t) {
      const int asy = asymId ? asymId[t] : 1;
      const uint8_t role = (t < (int)g_st.hRole.size()) ? g_st.hRole[t] : 0;
      const bool inMob = (g_st.nPpRes > 0 || g_st.nPpInert > 0) ? ((role & (4u | 32u)) != 0u) : (mobAsyms.count(asy) > 0);
      const bool inAnc = (mobAsyms.count(asy) == 0);
      if (!inMob && !inAnc) continue;
      for (int s = 0; s < dense; ++s) {
        const int a = t * dense + s;
        if (predMask[a] < 0.5f || refElement[a] <= 1) continue;
        if (inMob) ppiMobHeavy.push_back(a);
        else if (inAnc) ppiAncHeavy.push_back(a);
      }
    }
  }
  uploadIntVec(g_st.dPpiMobHeavy, ppiMobHeavy);
  uploadIntVec(g_st.dPpiAncHeavy, ppiAncHeavy);
  g_st.nPpiMobHeavy = (int)ppiMobHeavy.size();
  g_st.nPpiAncHeavy = (int)ppiAncHeavy.size();

  // Optional reference PDB/mmCIF for Kabsch frame (used by COORD_EXCL and FUNNEL)
  const std::string refPath = !c.funnelRef.empty() ? c.funnelRef : c.coordExclRef;
  if (!refPath.empty()) {
    auto recs = parseRefStructFile(refPath);
    double mobSum[3] = {0.0, 0.0, 0.0};
    int mobCnt = 0;
    for (const auto& r : recs) {
      bool isAnchor = !r.isHet && r.atomName == "CA";
      if (isAnchor && !funnelAnchorAsyms.empty()) {
        isAnchor = matchAsymSet(funnelAnchorAsyms, r.asym);
      } else if (isAnchor && !funnelMobileAsyms.empty()) {
        isAnchor = !matchAsymSet(funnelMobileAsyms, r.asym);
      } else if (isAnchor && funnelAnchorAsyms.empty() && funnelMobileAsyms.empty() && g_st.nLigand == 0) {
        isAnchor = (r.asym != defaultMobileAsym);
      }
      if (isAnchor) {
        auto it = caSlotByAsymRes.find({r.asym, r.resSeq});
        if (it != caSlotByAsymRes.end()) {
          g_st.hAnchorSlots.push_back(it->second);
          g_st.hAnchorRefXyz.push_back(r.x);
          g_st.hAnchorRefXyz.push_back(r.y);
          g_st.hAnchorRefXyz.push_back(r.z);
        }
      }
      bool isMobRec = false;
      if (!funnelMobileAsyms.empty()) {
        isMobRec = matchAsymSet(funnelMobileAsyms, r.asym);
      } else if (g_st.nLigand > 0) {
        isMobRec = r.isHet;
      } else {
        isMobRec = (r.asym == defaultMobileAsym && !r.isHet && r.atomName == "CA");
      }
      if (isMobRec) {
        mobSum[0] += r.x; mobSum[1] += r.y; mobSum[2] += r.z;
        ++mobCnt;
      }
    }
    if (mobCnt > 0) {
      g_st.hMobileRefCom[0] = (float)(mobSum[0] / mobCnt);
      g_st.hMobileRefCom[1] = (float)(mobSum[1] / mobCnt);
      g_st.hMobileRefCom[2] = (float)(mobSum[2] / mobCnt);
      g_st.hasMobileRefCom = true;
    }
    fprintf(stderr, "[STEER_ATOMS_INIT] protHeavy=%d ligHeavy=%d ligChains=%d steered=%d refAnchors=%zu mobSlots=%zu mobRefCom=(%.2f,%.2f,%.2f,ok=%d)\n",
            g_st.nProtHeavy, g_st.nLigHeavy, g_st.nLigChains, g_st.nSteeredAtoms,
            g_st.hAnchorSlots.size(), g_st.hMobileSlots.size(),
            g_st.hMobileRefCom[0], g_st.hMobileRefCom[1], g_st.hMobileRefCom[2],
            g_st.hasMobileRefCom ? 1 : 0);
  } else {
    fprintf(stderr, "[STEER_ATOMS_INIT] protHeavy=%d ligHeavy=%d ligChains=%d steered=%d\n",
            g_st.nProtHeavy, g_st.nLigHeavy, g_st.nLigChains, g_st.nSteeredAtoms);
  }
}

void steer_auto_sched_reset(void) {
  g_st.hPrevCom.clear();
  g_st.hasPrevCom = false;
  g_st.settledSteps = 0;
  g_st.autoSchedStep = 0;
}

int steer_auto_sched_check(const float* d, float sigma, size_t atoms, int ns, cudaStream_t stream) {
  const auto& c = cfg();
  if (!c.autoSched || !d || ns <= 0 || g_st.nSteeredAtoms <= 0 || !g_st.dSteeredAtoms) return 0;
  ++g_st.autoSchedStep;

  // Hard physical safety floor: never over-steer below min_sigma (default 2.5 A)!
  if (sigma <= c.autoMinSigma) {
    fprintf(stderr, "[STEER_AUTO_SCHED] floor-stop at step=%d sigma=%.3f <= min_sigma=%.2f\n",
            g_st.autoSchedStep, sigma, c.autoMinSigma);
    return 1;
  }

  // Only check COM settling once structure starts forming (sigma <= 30 A)
  if (sigma > 30.0f) return 0;

  if (ns * 3 > g_st.dComScratchCap) {
    if (g_st.dComScratch) cudaFree(g_st.dComScratch);
    cudaMalloc(&g_st.dComScratch, (size_t)ns * 3u * sizeof(float));
    g_st.dComScratchCap = ns * 3;
  }
  steerComK<<<(unsigned)ns, 256, 0, stream>>>(d, g_st.dSteeredAtoms, g_st.nSteeredAtoms, atoms, ns, g_st.dComScratch);
  std::vector<float> curCom((size_t)ns * 3u, 0.0f);
  cudaMemcpyAsync(curCom.data(), g_st.dComScratch, curCom.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  if (g_st.hasPrevCom && g_st.hPrevCom.size() == curCom.size()) {
    float sumDisp = 0.0f;
    for (int s = 0; s < ns; ++s) {
      const float dx = curCom[s * 3 + 0] - g_st.hPrevCom[s * 3 + 0];
      const float dy = curCom[s * 3 + 1] - g_st.hPrevCom[s * 3 + 1];
      const float dz = curCom[s * 3 + 2] - g_st.hPrevCom[s * 3 + 2];
      sumDisp += std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    const float meanDisp = sumDisp / (float)ns;
    if (meanDisp < c.autoTol) {
      ++g_st.settledSteps;
      if (g_st.settledSteps >= 2) {
        fprintf(stderr, "[STEER_AUTO_SCHED] settled-stop at step=%d sigma=%.3f mean_dCOM=%.3f < tol=%.2f\n",
                g_st.autoSchedStep, sigma, meanDisp, c.autoTol);
        return 1;
      }
    } else {
      g_st.settledSteps = 0;
    }
  }
  g_st.hPrevCom = std::move(curCom);
  g_st.hasPrevCom = true;
  return 0;
}

void steer_apply_coord_guidance(const float* dIn, float* dOut, float tHat, size_t atoms, int ns,
                                const int* motifSlots, const float* motifXyz, int motifCount,
                                cudaStream_t stream) {
  const auto& c = cfg();
  if (!dIn || !dOut || atoms == 0 || ns <= 0) return;
  const size_t all3 = atoms * (size_t)ns * 3u;
  if (dOut != dIn) {
    cudaMemcpyAsync(dOut, dIn, all3 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  }

  const bool doLl = (c.coordLl != 0 && g_st.nLigChains >= 2 && g_st.nLigHeavy > 0 && tHat >= 1.0f && tHat <= 30.0f);
  const bool doVdw = (c.coordVdw != 0 && g_st.nLigHeavy > 0 && g_st.nProtHeavy > 0 && tHat >= 0.05f && tHat <= 3.0f);
  const bool doPpiVdw = (c.coordVdw != 0 && g_st.nLigHeavy == 0 && g_st.nPpiMobHeavy > 0 && g_st.nPpiAncHeavy > 0 && tHat >= 0.03f && tHat <= 3.0f);
  const bool doExcl = (c.coordExclOn && tHat >= 2.0f && tHat <= 25.0f && !g_st.hSteeredHost.empty());
  if (!doLl && !doVdw && !doPpiVdw && !doExcl) return;

  if (doLl || doVdw || doPpiVdw) {
    if (all3 > g_st.dForceScratchCap) {
      if (g_st.dForceScratch) cudaFree(g_st.dForceScratch);
      cudaMalloc(&g_st.dForceScratch, all3 * sizeof(float));
      g_st.dForceScratchCap = all3;
    }
    cudaMemsetAsync(g_st.dForceScratch, 0, all3 * sizeof(float), stream);

    if (doLl) {
      const size_t total = (size_t)ns * (size_t)g_st.nLigHeavy;
      steerCoordLlK<<<(unsigned)((total + 255u) / 256u), 256, 0, stream>>>(
          dOut, g_st.dForceScratch, g_st.dLigHeavy, g_st.dLigHeavyAsym,
          g_st.nLigHeavy, atoms, ns, c.coordLlK, c.coordLlR);
      if (c.coordLlComR > 0.0f) {
        steerCoordLlComK<<<(unsigned)ns, 128, 0, stream>>>(
            dOut, g_st.dForceScratch, g_st.dLigChainOff, g_st.dLigChainAtoms,
            g_st.nLigChains, atoms, ns, c.coordLlK, c.coordLlComR);
      }
    }
    if (doVdw) {
      const size_t total = (size_t)ns * (size_t)g_st.nLigHeavy;
      steerCoordVdwK<<<(unsigned)((total + 255u) / 256u), 256, 0, stream>>>(
          dOut, g_st.dForceScratch, g_st.dLigHeavy, g_st.nLigHeavy,
          g_st.dProtHeavy, g_st.nProtHeavy, atoms, ns, c.coordVdwK, c.coordVdwR);
    }
    if (doPpiVdw) {
      const float rPpiVdw = c.coordVdwRExplicit ? c.coordVdwR : 2.15f;
      const size_t total = (size_t)ns * (size_t)g_st.nPpiMobHeavy;
      steerCoordVdwK<<<(unsigned)((total + 255u) / 256u), 256, 0, stream>>>(
          dOut, g_st.dForceScratch, g_st.dPpiMobHeavy, g_st.nPpiMobHeavy,
          g_st.dPpiAncHeavy, g_st.nPpiAncHeavy, atoms, ns, c.coordVdwK, rPpiVdw);
    }
    const float maxDisp = doLl ? std::min(1.5f, std::max(0.35f, 0.25f * tHat)) : 0.35f;
    const size_t totAtoms = atoms * (size_t)ns;
    steerApplyClampedForceK<<<(unsigned)((totAtoms + 255u) / 256u), 256, 0, stream>>>(
        dOut, g_st.dForceScratch, dOut, totAtoms, maxDisp);
  }

  if (doExcl) {
    std::vector<float> host(all3);
    cudaMemcpyAsync(host.data(), dOut, all3 * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    const bool useRefAnchors = (g_st.hAnchorSlots.size() >= 3);
    const bool useMotifAnchors = (!useRefAnchors && motifSlots && motifXyz && motifCount >= 3);
    const size_t kAnch = useRefAnchors ? g_st.hAnchorSlots.size() : (useMotifAnchors ? (size_t)motifCount : 0u);
    std::vector<float> fit((kAnch + 1) * 3, 0.0f), pred((kAnch + 1) * 3, 0.0f), w(kAnch + 1, 1.0f);
    w[kAnch] = 0.0f;

    for (int s = 0; s < ns; ++s) {
      float* x = host.data() + (size_t)s * atoms * 3u;
      float muDecoy[3] = {c.coordExclX, c.coordExclY, c.coordExclZ};
      if (kAnch >= 3) {
        for (size_t i = 0; i < kAnch; ++i) {
          const int slot = useRefAnchors ? g_st.hAnchorSlots[i] : motifSlots[i];
          for (int k = 0; k < 3; ++k) {
            pred[i * 3 + k] = x[(size_t)slot * 3u + k];
            fit[i * 3 + k] = useRefAnchors ? g_st.hAnchorRefXyz[i * 3 + k] : motifXyz[i * 3 + k];
          }
        }
        fit[kAnch * 3 + 0] = c.coordExclX;
        fit[kAnch * 3 + 1] = c.coordExclY;
        fit[kAnch * 3 + 2] = c.coordExclZ;
        pred[kAnch * 3 + 0] = pred[kAnch * 3 + 1] = pred[kAnch * 3 + 2] = 0.0f;
        rigidAlignHost(fit.data(), pred.data(), w.data(), (int)(kAnch + 1));
        muDecoy[0] = fit[kAnch * 3 + 0];
        muDecoy[1] = fit[kAnch * 3 + 1];
        muDecoy[2] = fit[kAnch * 3 + 2];
      }
      double com[3] = {0.0, 0.0, 0.0};
      for (int a : g_st.hSteeredHost) {
        com[0] += x[(size_t)a * 3u + 0u];
        com[1] += x[(size_t)a * 3u + 1u];
        com[2] += x[(size_t)a * 3u + 2u];
      }
      const double inv = 1.0 / (double)g_st.hSteeredHost.size();
      float dx = (float)(com[0] * inv) - muDecoy[0];
      float dy = (float)(com[1] * inv) - muDecoy[1];
      float dz = (float)(com[2] * inv) - muDecoy[2];
      float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (dist < c.coordExclR) {
        if (dist < 1e-3f) { dx = 1.0f; dy = 0.0f; dz = 0.0f; dist = 1.0f; }
        const float push = std::min(2.0f, c.coordExclK * (c.coordExclR - dist));
        const float sx = push * dx / dist, sy = push * dy / dist, sz = push * dz / dist;
        for (int a : g_st.hSteeredHost) {
          x[(size_t)a * 3u + 0u] += sx;
          x[(size_t)a * 3u + 1u] += sy;
          x[(size_t)a * 3u + 2u] += sz;
        }
      }
    }
    cudaMemcpyAsync(dOut, host.data(), all3 * sizeof(float), cudaMemcpyHostToDevice, stream);
  }
  ++g_st.coordCalls;
}

void steer_auto_hinge_from_contacts(const float* contacts, int n, cudaStream_t stream) {
  const auto& c = cfg();
  if (!c.autoHinge || !contacts || n != g_st.n || !g_st.dRole) return;

  std::vector<int> protToks;
  protToks.reserve(n);
  for (int i = 0; i < n; ++i) {
    if ((g_st.hRole[i] & 16u) == 0u) protToks.push_back(i);
  }
  const int m = (int)protToks.size();
  if (m < 8) return;

  // Build symmetric contact adjacency W[m x m] with backbone continuity +1.0
  std::vector<float> W((size_t)m * (size_t)m, 0.0f);
  std::vector<float> deg(m, 0.0f);
  for (int u = 0; u < m; ++u) {
    const int ti = protToks[u];
    for (int v = u + 1; v < m; ++v) {
      const int tj = protToks[v];
      float w = 0.5f * (contacts[(size_t)ti * (size_t)n + (size_t)tj] +
                        contacts[(size_t)tj * (size_t)n + (size_t)ti]);
      if (g_st.hAsym[ti] == g_st.hAsym[tj] && std::abs(g_st.hResIdx[ti] - g_st.hResIdx[tj]) == 1) {
        w += 1.0f;
      }
      if (w > 1e-4f) {
        W[(size_t)u * (size_t)m + (size_t)v] = w;
        W[(size_t)v * (size_t)m + (size_t)u] = w;
        deg[u] += w;
        deg[v] += w;
      }
    }
  }
  float dMax = 0.0f;
  for (int u = 0; u < m; ++u) if (deg[u] > dMax) dMax = deg[u];
  dMax += 1.0f;

  // 30-step power iteration for Fiedler vector of L = D - W (2nd largest of M = (dMax*I - D) + W, orth to 1)
  std::vector<float> vec(m, 0.0f), nxt(m, 0.0f);
  for (int u = 0; u < m; ++u) vec[u] = (float)u - 0.5f * (float)(m - 1);
  auto orthNorm = [&](std::vector<float>& a) {
    double mean = 0.0;
    for (float x : a) mean += x;
    mean /= (double)a.size();
    double n2 = 0.0;
    for (float& x : a) { x -= (float)mean; n2 += (double)x * (double)x; }
    const float inv = (n2 > 1e-12) ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
    for (float& x : a) x *= inv;
  };
  orthNorm(vec);

  for (int it = 0; it < 30; ++it) {
    for (int u = 0; u < m; ++u) {
      float acc = (dMax - deg[u]) * vec[u];
      const float* row = W.data() + (size_t)u * (size_t)m;
      for (int v = 0; v < m; ++v) acc += row[v] * vec[v];
      nxt[u] = acc;
    }
    orthNorm(nxt);
    vec.swap(nxt);
  }

  // Partition D1 / D2 at 0.0 (fallback to median if degenerate < 10%)
  float cut = 0.0f;
  int nD1 = 0;
  for (int u = 0; u < m; ++u) if (vec[u] < cut) ++nD1;
  if (nD1 < m / 10 || nD1 > m - m / 10) {
    std::vector<float> sorted = vec;
    std::nth_element(sorted.begin(), sorted.begin() + m / 2, sorted.end());
    cut = sorted[m / 2];
    nD1 = 0;
    for (int u = 0; u < m; ++u) if (vec[u] < cut) ++nD1;
  }

  int d1MinRes = 1000000000, d1MaxRes = -1;
  for (int u = 0; u < m; ++u) {
    const int ti = protToks[u];
    if (vec[u] < cut) {
      g_st.hRole[ti] |= 4u;
      if (g_st.hResIdx[ti] < d1MinRes) d1MinRes = g_st.hResIdx[ti];
      if (g_st.hResIdx[ti] > d1MaxRes) d1MaxRes = g_st.hResIdx[ti];
    } else {
      g_st.hRole[ti] &= (uint8_t)(~4u);
    }
  }
  g_st.nPpRes = nD1;
  g_st.autoHingeDone = true;
  cudaMemcpyAsync(g_st.dRole, g_st.hRole.data(), (size_t)n * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);

  if (c.hingeGuard == 0) {
    g_st.hasIntraGuard = false;
  } else {
    // Upload intra-domain guard: protects same-chain D_i == D_j with |res_i - res_j| < 64 (DIAG=2) or cp0 > 0.20
    const size_t n2 = (size_t)n * (size_t)n;
    std::vector<uint8_t> hGuard(n2, 0);
    for (int u = 0; u < m; ++u) {
      const int ti = protToks[u];
      const bool di = (g_st.hRole[ti] & 4u) != 0u;
      for (int v = u + 1; v < m; ++v) {
        const int tj = protToks[v];
        if (g_st.hAsym[ti] != g_st.hAsym[tj]) continue;
        const bool dj = (g_st.hRole[tj] & 4u) != 0u;
        if (di != dj) continue;
        const float cp = 0.5f * (contacts[(size_t)ti * (size_t)n + (size_t)tj] +
                                 contacts[(size_t)tj * (size_t)n + (size_t)ti]);
        if (std::abs(g_st.hResIdx[ti] - g_st.hResIdx[tj]) < 64 || cp > 0.20f) {
          hGuard[(size_t)ti * (size_t)n + (size_t)tj] = 1u;
          hGuard[(size_t)tj * (size_t)n + (size_t)ti] = 1u;
        }
      }
    }
    if (n2 > g_st.dIntraGuardCap) {
      if (g_st.dIntraGuard) cudaFree(g_st.dIntraGuard);
      cudaMalloc(&g_st.dIntraGuard, n2 * sizeof(uint8_t));
      g_st.dIntraGuardCap = n2;
    }
    cudaMemcpyAsync(g_st.dIntraGuard, hGuard.data(), n2 * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
    g_st.hasIntraGuard = true;
  }

  fprintf(stderr, "[STEER_AUTO_HINGE] nProt=%d D1=%d(res %d..%d) D2=%d fiedler_cut=%.4f opmGamma=%.2f(sep>=%d,pass<=%d) triMulGamma=%.2f(pass<=%d) guard=%d\n",
          m, nD1, d1MinRes, d1MaxRes, m - nD1, cut, c.opmGamma, c.opmMinSep, c.opmMaxPass, c.trimulGamma, c.trimulMaxPass, c.hingeGuard);
}

static void launchPairDamp(void* pair, const void* zPre, int n, int C, int pairDtype,
                           float gamma, int minSep, int maxPass, int requireCrossDomain, int ppSameChainOnly,
                           cudaStream_t stream) {
  const size_t total = (size_t)n * (size_t)n * (size_t)C;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  if (pairDtype == 0) {
    steerPairDampK<float><<<grid, 256, 0, stream>>>(
        pair, zPre, g_st.dRole, g_st.dResPos, g_st.dPassIdx,
        n, C, gamma, minSep, maxPass, requireCrossDomain, ppSameChainOnly);
  } else if (pairDtype == 1) {
    steerPairDampK<__nv_bfloat16><<<grid, 256, 0, stream>>>(
        pair, zPre, g_st.dRole, g_st.dResPos, g_st.dPassIdx,
        n, C, gamma, minSep, maxPass, requireCrossDomain, ppSameChainOnly);
  } else {
    steerPairDampK<half><<<grid, 256, 0, stream>>>(
        pair, zPre, g_st.dRole, g_st.dResPos, g_st.dPassIdx,
        n, C, gamma, minSep, maxPass, requireCrossDomain, ppSameChainOnly);
  }
}

void steer_apply_opm_damp(void* pair, const void* zPre, int n, int C, int pairDtype,
                          cudaStream_t stream) {
  const auto& c = cfg();
  if (!steer_opm_damping_enabled() || !pair || !zPre || !g_st.dRole || !g_st.dResPos || n != g_st.n) return;
  const int reqCross = (c.autoHinge != 0 || !c.ppResSpec.empty()) ? 1 : 0;
  launchPairDamp(pair, zPre, n, C, pairDtype, c.opmGamma, c.opmMinSep, c.opmMaxPass, reqCross, c.ppSameChainOnly, stream);
  ++g_st.opmDampCalls;
}

int steer_disto_branch_enabled(void) {
  return cfg().distoBranch != 0 ? 1 : 0;
}

int steer_disto_log_enabled(void) {
  return cfg().distoLog != 0 ? 1 : 0;
}

int steer_pair_suppress_enabled(int pass, int lastPass) {
  if (g_st.suppressTrunk) return 0;
  const auto& c = cfg();
  if (c.pairSuppressAlpha < -10.0f) return 0;
  const int hi = std::min(c.pairSuppressMaxPass, lastPass);
  return (pass >= c.pairSuppressMinPass && pass <= hi) ? 1 : 0;
}

void steer_disto_branch_from_contacts(const float* contacts, int n, int pass, cudaStream_t stream) {
  const auto& c = cfg();
  if (!c.distoBranch || !contacts || n != g_st.n || !g_st.dRole) return;
  int autoMasked = 0;
  float maxCp = 0.0f;
  if (g_st.nLigand > 0 && g_st.nMasked == 0) {
    std::vector<std::pair<float, int>> scores;
    for (int j = 0; j < n; ++j) {
      if ((g_st.hRole[j] & 16u) != 0u) continue;
      float mx = 0.0f;
      for (int i = 0; i < n; ++i) {
        if ((g_st.hRole[i] & 3u) != 2u) continue;
        float v = 0.5f * (contacts[(size_t)i * (size_t)n + (size_t)j] + contacts[(size_t)j * (size_t)n + (size_t)i]);
        if (v > mx) mx = v;
      }
      if (mx > maxCp) maxCp = mx;
      scores.push_back({mx, j});
    }
    std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& sc : scores) {
      if (sc.first >= c.distoThr && autoMasked < c.distoTopK) {
        g_st.hRole[sc.second] = (uint8_t)((g_st.hRole[sc.second] & ~3u) | 1u);
        ++autoMasked;
      }
    }
    if (autoMasked == 0 && maxCp >= 0.08f) {
      for (int k = 0; k < std::min(16, (int)scores.size()); ++k) {
        if (scores[k].first >= 0.05f) {
          g_st.hRole[scores[k].second] = (uint8_t)((g_st.hRole[scores[k].second] & ~3u) | 1u);
          ++autoMasked;
        }
      }
    }
    if (autoMasked > 0) {
      g_st.nMasked = autoMasked;
      cudaMemcpyAsync(g_st.dRole, g_st.hRole.data(), (size_t)n * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
    }
  } else if (g_st.nLigand == 0 && g_st.nPpRes > 0 && g_st.nPpResB == 0) {
    std::vector<std::pair<float, int>> scores;
    for (int j = 0; j < n; ++j) {
      if ((g_st.hRole[j] & (16u | 4u | 32u)) != 0u) continue;
      float mx = 0.0f;
      for (int i = 0; i < n; ++i) {
        if ((g_st.hRole[i] & 4u) == 0u || g_st.hAsym[i] == g_st.hAsym[j]) continue;
        float v = 0.5f * (contacts[(size_t)i * (size_t)n + (size_t)j] + contacts[(size_t)j * (size_t)n + (size_t)i]);
        if (v > mx) mx = v;
      }
      if (mx > maxCp) maxCp = mx;
      scores.push_back({mx, j});
    }
    std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& sc : scores) {
      if (sc.first >= c.distoThr && autoMasked < c.distoTopK) {
        g_st.hRole[sc.second] |= 8u;
        ++autoMasked;
      }
    }
    if (autoMasked == 0 && maxCp >= 0.08f) {
      for (int k = 0; k < std::min(16, (int)scores.size()); ++k) {
        if (scores[k].first >= 0.05f) {
          g_st.hRole[scores[k].second] |= 8u;
          ++autoMasked;
        }
      }
    }
    if (autoMasked > 0) {
      g_st.nPpResB = autoMasked;
      cudaMemcpyAsync(g_st.dRole, g_st.hRole.data(), (size_t)n * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
      if (g_st.dHasPpResB) {
        int one = 1;
        cudaMemcpyAsync(g_st.dHasPpResB, &one, sizeof(int), cudaMemcpyHostToDevice, stream);
      }
    }
  }
  fprintf(stderr, "[STEER_DISTO_BRANCH] pass=%d autoMasked=%d maxCp=%.3f\n", pass, autoMasked, maxCp);
}

void steer_disto_log_from_contacts(const float* contacts, int n, int pass, int lastPass) {
  if (!cfg().distoLog || !contacts || n != g_st.n) return;
  float decoyMax = 0.0f, altMax = 0.0f;
  double decoySum = 0.0;
  int decoyCnt = 0;
  const bool plMode = (g_st.nLigand > 0);
  for (int i = 0; i < n; ++i) {
    const uint8_t ri = g_st.hRole[i];
    if (plMode) {
      if ((ri & 3u) != 2u) continue;
      for (int j = 0; j < n; ++j) {
        const uint8_t rj = g_st.hRole[j];
        if ((rj & 16u) != 0u) continue;
        float v = 0.5f * (contacts[(size_t)i * (size_t)n + (size_t)j] + contacts[(size_t)j * (size_t)n + (size_t)i]);
        if ((rj & 3u) == 1u) {
          if (v > decoyMax) decoyMax = v;
          decoySum += v; ++decoyCnt;
        } else {
          if (v > altMax) altMax = v;
        }
      }
    } else if (g_st.nPpRes > 0) {
      if ((ri & 4u) == 0u) continue;
      for (int j = 0; j < n; ++j) {
        const uint8_t rj = g_st.hRole[j];
        if ((rj & (16u | 4u | 32u)) != 0u || g_st.hAsym[i] == g_st.hAsym[j]) continue;
        float v = 0.5f * (contacts[(size_t)i * (size_t)n + (size_t)j] + contacts[(size_t)j * (size_t)n + (size_t)i]);
        if ((rj & 8u) != 0u) {
          if (v > decoyMax) decoyMax = v;
          decoySum += v; ++decoyCnt;
        } else {
          if (v > altMax) altMax = v;
        }
      }
    }
  }
  const float decoyMean = (decoyCnt > 0) ? (float)(decoySum / (double)decoyCnt) : 0.0f;
  fprintf(stderr, "[STEER_DISTO] pass=%d/%d decoyMax=%.3f decoyMean=%.3f altMax=%.3f\n",
          pass, lastPass, decoyMax, decoyMean, altMax);
}

void steer_apply_pair_suppress(void* pair, int n, int C, int pairDtype, int pass, int lastPass,
                               cudaStream_t stream) {
  const auto& c = cfg();
  if (!steer_pair_suppress_enabled(pass, lastPass) || !pair || !g_st.dRole || !g_st.dResPos || n != g_st.n || C <= 0) return;
  const int hasPpResB = (g_st.nPpResB > 0) ? 1 : 0;
  if (g_st.nMasked == 0 && !hasPpResB && g_st.nPpInert == 0) return;
  const size_t total = (size_t)n * (size_t)n * (size_t)C;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  if (pairDtype == 0) {
    steerSuppressDecoyPairK<float><<<grid, 256, 0, stream>>>(pair, g_st.dRole, g_st.dResPos, n, C, c.pairSuppressAlpha, hasPpResB);
  } else if (pairDtype == 1) {
    steerSuppressDecoyPairK<__nv_bfloat16><<<grid, 256, 0, stream>>>(pair, g_st.dRole, g_st.dResPos, n, C, c.pairSuppressAlpha, hasPpResB);
  } else {
    steerSuppressDecoyPairK<half><<<grid, 256, 0, stream>>>(pair, g_st.dRole, g_st.dResPos, n, C, c.pairSuppressAlpha, hasPpResB);
  }
}

void steer_reinit_after_swap_batch(int nD, int dense, const int* asymId, const int* isLigand,
                                   const int* residueIndex, const float* refPos, const float* refMask,
                                   const float* predMask, const int* refElement, const int* refSpaceUid,
                                   const int* atomNameChars, cudaStream_t stream) {
  if (!steerAnyActive() || nD <= 0) return;
  // Save residue-level roles (including any DISTO_BRANCH auto-masked bits) keyed by (asym, resIdx)
  std::map<std::pair<int, int>, uint8_t> savedRole;
  for (int i = 0; i < g_st.n && i < (int)g_st.hRole.size(); ++i) {
    savedRole[{g_st.hAsym[i], g_st.hResIdx[i]}] = g_st.hRole[i];
  }
  const uint64_t seed = g_st.foldSeed;
  steer_init_fold(nD, asymId, isLigand, residueIndex, seed, stream);
  if (g_st.dRole && !savedRole.empty()) {
    int nMasked = 0, nPpResB = 0;
    for (int i = 0; i < nD; ++i) {
      auto it = savedRole.find({g_st.hAsym[i], g_st.hResIdx[i]});
      if (it != savedRole.end()) {
        uint8_t sr = it->second;
        if ((sr & 3u) == 1u && (g_st.hRole[i] & 16u) == 0u) {
          g_st.hRole[i] = (uint8_t)((g_st.hRole[i] & ~3u) | 1u);
          ++nMasked;
        }
        if ((sr & 8u) != 0u) {
          g_st.hRole[i] |= 8u;
          ++nPpResB;
        }
      }
    }
    if (nMasked > g_st.nMasked) g_st.nMasked = nMasked;
    if (nPpResB > g_st.nPpResB) g_st.nPpResB = nPpResB;
    cudaMemcpyAsync(g_st.dRole, g_st.hRole.data(), (size_t)nD * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
    if (g_st.dHasPpResB && g_st.nPpResB > 0) {
      int one = 1;
      cudaMemcpyAsync(g_st.dHasPpResB, &one, sizeof(int), cudaMemcpyHostToDevice, stream);
    }
  }
  if (cfg().chiralFix && refPos && refMask && refElement && refSpaceUid) {
    steer_init_chiral(nD, dense, refPos, refMask, refElement, refSpaceUid, isLigand, stream);
  }
  if (predMask && refElement) {
    steer_init_atoms(nD, dense, predMask, refElement, atomNameChars, asymId, isLigand, residueIndex, stream);
  }
  fprintf(stderr, "[STEER_SWAP_BATCH] reinit nD=%d dense=%d nMasked=%d nPpResB=%d nLigHeavy=%d\n",
          nD, dense, g_st.nMasked, g_st.nPpResB, g_st.nLigHeavy);
}

void steer_apply_trimul_damp(void* pair, const void* zPre, int n, int C, int pairDtype,
                             cudaStream_t stream) {
  const auto& c = cfg();
  if (!steer_trimul_damping_enabled() || !pair || !zPre || !g_st.dRole || !g_st.dResPos || n != g_st.n) return;
  const int reqCross = (c.autoHinge != 0 || !c.ppResSpec.empty()) ? 1 : 0;
  launchPairDamp(pair, zPre, n, C, pairDtype, c.trimulGamma, c.ppMinSep, c.trimulMaxPass, reqCross, c.ppSameChainOnly, stream);
  ++g_st.triMulDampCalls;
}

void steer_apply_funnel_probe(const float* dIn, float* dOut, float tHat, size_t atoms, int ns,
                              const int* motifSlots, const float* motifXyz, int motifCount,
                              cudaStream_t stream) {
  const auto& c = cfg();
  if (c.funnelSigma <= 0.0f || tHat <= c.funnelSigma || !dIn || !dOut || atoms == 0 || ns <= 0) return;
  const size_t all3 = atoms * (size_t)ns * 3u;
  if (dOut != dIn) {
    cudaMemcpyAsync(dOut, dIn, all3 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  }
  if (g_st.hMobileSlots.empty()) return;

  const bool useRef = (g_st.hAnchorSlots.size() >= 3 && g_st.hasMobileRefCom);
  // Optional fallback to --motif if no AF3_STEER_FUNNEL_REF was set
  std::vector<int> mAnchSlots;
  std::vector<float> mAnchXyz;
  float mobRefCom[3] = {g_st.hMobileRefCom[0], g_st.hMobileRefCom[1], g_st.hMobileRefCom[2]};
  bool ok = useRef;
  if (!ok && motifSlots && motifXyz && motifCount >= 4) {
    double mSum[3] = {0.0, 0.0, 0.0};
    int mCnt = 0;
    for (int i = 0; i < motifCount; ++i) {
      bool inMob = std::binary_search(g_st.hMobileSlots.begin(), g_st.hMobileSlots.end(), motifSlots[i]);
      if (inMob) {
        mSum[0] += motifXyz[i * 3 + 0]; mSum[1] += motifXyz[i * 3 + 1]; mSum[2] += motifXyz[i * 3 + 2];
        ++mCnt;
      } else {
        mAnchSlots.push_back(motifSlots[i]);
        mAnchXyz.push_back(motifXyz[i * 3 + 0]);
        mAnchXyz.push_back(motifXyz[i * 3 + 1]);
        mAnchXyz.push_back(motifXyz[i * 3 + 2]);
      }
    }
    if (mAnchSlots.size() >= 3 && mCnt > 0) {
      mobRefCom[0] = (float)(mSum[0] / mCnt);
      mobRefCom[1] = (float)(mSum[1] / mCnt);
      mobRefCom[2] = (float)(mSum[2] / mCnt);
      ok = true;
    }
  }
  if (!ok) return;

  const std::vector<int>& anchSlots = useRef ? g_st.hAnchorSlots : mAnchSlots;
  const std::vector<float>& anchXyz = useRef ? g_st.hAnchorRefXyz : mAnchXyz;
  const size_t kAnch = anchSlots.size();

  std::vector<float> host(all3);
  cudaMemcpyAsync(host.data(), dOut, all3 * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  std::vector<float> fit((kAnch + 1) * 3, 0.0f), pred((kAnch + 1) * 3, 0.0f), w(kAnch + 1, 1.0f);
  w[kAnch] = 0.0f;

  for (int s = 0; s < ns; ++s) {
    float* x = host.data() + (size_t)s * atoms * 3u;
    for (size_t i = 0; i < kAnch; ++i) {
      const int slot = anchSlots[i];
      for (int k = 0; k < 3; ++k) {
        pred[i * 3 + k] = x[(size_t)slot * 3u + k];
        fit[i * 3 + k] = anchXyz[i * 3 + k];
      }
    }
    fit[kAnch * 3 + 0] = mobRefCom[0];
    fit[kAnch * 3 + 1] = mobRefCom[1];
    fit[kAnch * 3 + 2] = mobRefCom[2];
    pred[kAnch * 3 + 0] = pred[kAnch * 3 + 1] = pred[kAnch * 3 + 2] = 0.0f;
    rigidAlignHost(fit.data(), pred.data(), w.data(), (int)(kAnch + 1));

    const float tgtX = fit[kAnch * 3 + 0];
    const float tgtY = fit[kAnch * 3 + 1];
    const float tgtZ = fit[kAnch * 3 + 2];

    double cur[3] = {0.0, 0.0, 0.0};
    for (int a : g_st.hMobileSlots) {
      cur[0] += x[(size_t)a * 3u + 0u];
      cur[1] += x[(size_t)a * 3u + 1u];
      cur[2] += x[(size_t)a * 3u + 2u];
    }
    const double inv = 1.0 / (double)g_st.hMobileSlots.size();
    const float dx = tgtX - (float)(cur[0] * inv);
    const float dy = tgtY - (float)(cur[1] * inv);
    const float dz = tgtZ - (float)(cur[2] * inv);
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dist > c.funnelTol && dist > 1e-4f) {
      const float pullFrac = c.funnelK * (1.0f - c.funnelTol / dist);
      const float stepLen = std::min(20.0f, pullFrac * dist);
      const float sx = stepLen * dx / dist;
      const float sy = stepLen * dy / dist;
      const float sz = stepLen * dz / dist;
      for (int a : g_st.hMobileSlots) {
        x[(size_t)a * 3u + 0u] += sx;
        x[(size_t)a * 3u + 1u] += sy;
        x[(size_t)a * 3u + 2u] += sz;
      }
    }
  }
  cudaMemcpyAsync(dOut, host.data(), all3 * sizeof(float), cudaMemcpyHostToDevice, stream);
  ++g_st.funnelCalls;
}

static std::string diagAsymName(int asym) {
  int n = std::max(1, asym);
  std::string out;
  while (n > 0) {
    int rem = (n - 1) % 26;
    n = (n - 1) / 26;
    out.push_back((char)('A' + rem));
  }
  std::reverse(out.begin(), out.end());
  return out;
}

static void scanCrossCompDiag(const float* contacts, int n,
                              std::vector<SteerState::DiagPairRec>& outTop8,
                              float& outAltMax) {
  outTop8.clear();
  outAltMax = 0.0f;
  const size_t totalElems = (size_t)n * (size_t)n;
  const bool hasComp = (g_st.hCompId.size() >= (size_t)n);
  const bool hasAsym = (g_st.hAsym.size() >= (size_t)n);
  const bool hasRes  = (g_st.hResIdx.size() >= (size_t)n);
  const bool hasBias = (g_st.hBias2D.size() == totalElems);
  const int kTop = 8;
  outTop8.reserve(kTop + 1);
  for (int i = 0; i < n; ++i) {
    const size_t rowOff = (size_t)i * (size_t)n;
    const int ci = hasComp ? g_st.hCompId[i] : (hasAsym ? g_st.hAsym[i] : 0);
    for (int j = i + 5; j < n; ++j) {
      const int cj = hasComp ? g_st.hCompId[j] : (hasAsym ? g_st.hAsym[j] : 0);
      if (hasComp && ci == cj) continue;
      const size_t idx = rowOff + (size_t)j;
      const float p = contacts[idx];
      const float b = hasBias ? g_st.hBias2D[idx] : 0.0f;
      if (b <= 0.0f && b >= -0.5f && p > outAltMax) outAltMax = p;
      if ((int)outTop8.size() < kTop || p > outTop8.back().p) {
        SteerState::DiagPairRec rec;
        rec.i = i;
        rec.j = j;
        rec.asymI = hasAsym ? g_st.hAsym[i] : 1;
        rec.resI  = hasRes  ? g_st.hResIdx[i] : (i + 1);
        rec.asymJ = hasAsym ? g_st.hAsym[j] : 1;
        rec.resJ  = hasRes  ? g_st.hResIdx[j] : (j + 1);
        rec.p = p;
        rec.b = b;
        outTop8.push_back(rec);
        std::sort(outTop8.begin(), outTop8.end(),
                  [](const SteerState::DiagPairRec& a, const SteerState::DiagPairRec& b) { return a.p > b.p; });
        if ((int)outTop8.size() > kTop) outTop8.pop_back();
      }
    }
  }
}

static void writeDiagPairArray(FILE* f, const std::vector<SteerState::DiagPairRec>& arr) {
  fprintf(f, "[");
  for (size_t k = 0; k < arr.size(); ++k) {
    const auto& r = arr[k];
    if (k > 0) fprintf(f, ",");
    fprintf(f, "{\"i\":%d,\"j\":%d,\"chain_i\":\"%s\",\"res_i\":%d,\"chain_j\":\"%s\",\"res_j\":%d,\"p\":%.4f,\"b\":%.3f}",
            r.i, r.j, diagAsymName(r.asymI).c_str(), r.resI,
            diagAsymName(r.asymJ).c_str(), r.resJ, r.p, r.b);
  }
  fprintf(f, "]");
}

static void writeThermostatDiagJson(int rStop, const char* stopReason) {
  const auto& c = cfg();
  if (c.diagJson.empty() || g_st.diagWritten) return;
  FILE* f = fopen(c.diagJson.c_str(), "w");
  if (!f) {
    fprintf(stderr, "[steer-diag] WARN: cannot open %s for writing\n", c.diagJson.c_str());
    return;
  }
  const int clean = (g_st.adaptReleasePass >= 0 && rStop > g_st.adaptReleasePass)
                        ? (rStop - g_st.adaptReleasePass)
                        : 0;
  fprintf(f, "{\"stop_reason\":\"%s\",", stopReason ? stopReason : "CAP");
  if (g_st.adaptReleasePass >= 0) fprintf(f, "\"p_star\":%d,", g_st.adaptReleasePass);
  else fprintf(f, "\"p_star\":null,");
  fprintf(f, "\"r_stop\":%d,\"clean_passes\":%d,", rStop, clean);
  if (g_st.adaptReleasePass >= 0) fprintf(f, "\"release_mw\":%.4f,", g_st.adaptReleaseMSeed);
  else fprintf(f, "\"release_mw\":null,");
  fprintf(f, "\"cap_pairs\":%d,\"n_pos\":%zu,\"n_neg\":%zu,\"reverted_to_peak\":%s,\"passes\":[",
          g_st.adaptEffCap, g_st.posIdx.size(), g_st.negIdx.size(),
          (c.adaptRevertSnap && stopReason && std::strcmp(stopReason, "SNAPBACK") == 0) ? "true" : "false");
  for (size_t k = 0; k < g_st.diagPasses.size(); ++k) {
    const auto& p = g_st.diagPasses[k];
    if (k > 0) fprintf(f, ",");
    fprintf(f, "{\"pass\":%d,\"stage\":\"%c\",\"clean\":%d,\"mw_cap\":%.4f,\"mw_raw\":%.4f,\"mw_bar\":%.4f,\"m_neg_mean\":%.4f,\"m_neg_max\":%.4f,\"m_alt_max\":%.4f}",
            p.pass, p.stage, p.clean, p.mwCap, p.mwRaw, p.mwBar, p.mNegMean, p.mNegMax, p.mAltMax);
  }
  fprintf(f, "],\"keyframes\":{\"0\":");
  writeDiagPairArray(f, g_st.diagKf0);
  if (!g_st.diagKfPStar.empty()) {
    fprintf(f, ",\"p_star\":");
    writeDiagPairArray(f, g_st.diagKfPStar);
  }
  if (!g_st.diagKfRStop.empty()) {
    fprintf(f, ",\"r_stop\":");
    writeDiagPairArray(f, g_st.diagKfRStop);
  }
  fprintf(f, "}}\n");
  fclose(f);
  g_st.diagWritten = true;
}

int steer_adaptive_release_enabled(int pass) {
  const auto& c = cfg();
  if (c.adaptScout) {
    return (pass >= 2) ? 1 : 0;
  }
  if (!g_st.hasPairBias2D) return 0;
  if (!c.adaptRelease) {
    return !c.diagJson.empty() ? 1 : 0;
  }
  if (c.adaptMode == "plateau" || c.adaptMode == "universal") {
    return (pass >= 0) ? 1 : 0;
  }
  if (g_st.adaptReleased) return 0;
  if (pass < c.bias2dPassLo || pass > g_cfg.bias2dPassHi) return 0;
  return 1;
}

int steer_adaptive_should_stop(void) {
  return g_st.adaptStopNow ? 1 : 0;
}

int steer_adaptive_aborted(void) {
  return g_st.adaptAborted ? 1 : 0;
}

int steer_adaptive_revert_action(void) {
  const int a = g_st.adaptRevertAction;
  g_st.adaptRevertAction = 0;
  return a;
}

float steer_adaptive_peak_m_seed(void) {
  return g_st.adaptReleaseMSeed;
}

void steer_adaptive_release_check(const float* contacts, int n, int pass, int lastPass,
                                  cudaStream_t stream) {
  const auto& c = cfg();
  if (!contacts || n <= 0 || (g_st.n > 0 && n != g_st.n)) return;
  const size_t totalElems = (size_t)n * (size_t)n;

  // Mode 1: Adaptive Repelled Scout (AF3_STEER_ADAPT_SCOUT=1)
  if (c.adaptScout) {
    if (pass < 2) return;
    float maxNovel = 0.0f;
    const bool useNegMask = (g_st.hasPairBias2D && !g_st.negIdx.empty() && g_st.negMask.size() == totalElems);
    const bool hasRole = (g_st.hRole.size() >= (size_t)n);
    const bool hasAsym = (g_st.hAsym.size() >= (size_t)n);
    const bool isLigMode = (g_st.nLigand > 0);
    const bool isPpMode  = (!isLigMode && g_st.nPpRes > 0);
    for (int i = 0; i < n; ++i) {
      const size_t rowOff = (size_t)i * (size_t)n;
      const uint8_t ri = hasRole ? g_st.hRole[i] : 0u;
      const int ai = hasAsym ? g_st.hAsym[i] : 0;
      for (int j = i + 5; j < n; ++j) {
        const size_t idx = rowOff + (size_t)j;
        const uint8_t rj = hasRole ? g_st.hRole[j] : 0u;
        const int aj = hasAsym ? g_st.hAsym[j] : 0;
        // Restrict strictly to cross-interface pairs (avoid intra-protein folding contacts!)
        if (isLigMode) {
          const bool iLig = ((ri & 3u) == 2u);
          const bool jLig = ((rj & 3u) == 2u);
          const bool iProt = ((ri & 16u) == 0u);
          const bool jProt = ((rj & 16u) == 0u);
          if (!((iLig && jProt) || (jLig && iProt))) continue;
          if (!useNegMask && g_st.nMasked > 0) {
            if ((iLig && (rj & 3u) == 1u) || (jLig && (ri & 3u) == 1u)) continue;
          }
        } else if (isPpMode) {
          if (hasAsym && ai == aj) continue;
          const bool iFoc = ((ri & 4u) != 0u);
          const bool jFoc = ((rj & 4u) != 0u);
          if (iFoc == jFoc) continue;
          if ((ri & 16u) != 0u || (rj & 16u) != 0u) continue;
          if (!useNegMask && g_st.nPpResB > 0) {
            if ((iFoc && (rj & 8u) != 0u) || (jFoc && (ri & 8u) != 0u)) continue;
          }
        } else {
          if (hasAsym && ai == aj) continue;
        }
        if (useNegMask && g_st.negMask[idx]) continue;
        const float v = contacts[idx];
        if (v > maxNovel) maxNovel = v;
      }
    }
    fprintf(stderr, "[steer-scout] pass=%d/%d max_novel=%.3f (neg=%zu)\n",
            pass, lastPass, maxNovel, g_st.negIdx.size());
    if (maxNovel >= 0.15f) {
      g_st.adaptStopNow = true;
      fprintf(stderr, "[steer-scout] EARLY_PEAK pass=%d max_novel=%.3f\n", pass, maxNovel);
    }
    return;
  }

  if (!g_st.hasPairBias2D) return;
  const bool emitDiag = !c.diagJson.empty();
  double sumDecoy = 0.0;
  float maxDecoy = 0.0f;
  for (size_t idx : g_st.negIdx) {
    if (idx < totalElems) {
      const float v = contacts[idx];
      sumDecoy += (double)v;
      if (v > maxDecoy) maxDecoy = v;
    }
  }
  const float mDecoy = !g_st.negIdx.empty() ? (float)(sumDecoy / (double)g_st.negIdx.size()) : 0.0f;

  // Sustained exclusion telemetry-only mode (AF3_STEER_ADAPT_RELEASE=0 + AF3_STEER_DIAG_JSON)
  if (!c.adaptRelease) {
    if (emitDiag) {
      std::vector<SteerState::DiagPairRec> top8;
      float mAltMax = 0.0f;
      scanCrossCompDiag(contacts, n, top8, mAltMax);
      SteerState::DiagPassRec dp;
      dp.pass = pass;
      dp.stage = 'A';
      dp.clean = 0;
      dp.mwCap = 1.0f;
      dp.mwRaw = 1.0f;
      dp.mwBar = 1.0f;
      dp.mNegMean = mDecoy;
      dp.mNegMax = maxDecoy;
      dp.mAltMax = mAltMax;
      g_st.diagPasses.push_back(dp);
      if (pass == 0) g_st.diagKf0 = top8;
      if (pass >= lastPass) {
        g_st.diagKfRStop = top8;
        writeThermostatDiagJson(pass, "SUSTAINED");
      }
    }
    return;
  }

  double sumSeed = 0.0;
  for (size_t idx : g_st.posIdx) {
    if (idx < totalElems) sumSeed += contacts[idx];
  }
  const float mSeed = !g_st.posIdx.empty() ? (float)(sumSeed / (double)g_st.posIdx.size()) : 1.0f;

  // Mode 2a: Universal Capacity-Normalized Exhaustive-Partition Thermostat
  if (c.adaptMode == "universal") {
    double wSeed = 0.0;
    const size_t nPos = g_st.posIdx.size();
    for (size_t k = 0; k < nPos; ++k) {
      const size_t idx = g_st.posIdx[k];
      if (idx < totalElems) wSeed += (double)g_st.posW[k] * (double)contacts[idx];
    }
    const float mwRaw = (g_st.posWSum > 0.0) ? (float)(wSeed / g_st.posWSum) : 1.0f;
    float mw = mwRaw;
    if (g_st.adaptEffCap > 0 && (int)nPos > g_st.adaptEffCap) {
      std::vector<std::pair<float, float>> wpPairs;
      wpPairs.reserve(nPos);
      for (size_t k = 0; k < nPos; ++k) {
        const size_t idx = g_st.posIdx[k];
        const float p = (idx < totalElems) ? contacts[idx] : 0.0f;
        const float w = g_st.posW[k];
        wpPairs.push_back({w * p, w});
      }
      const int capK = g_st.adaptEffCap;
      std::nth_element(wpPairs.begin(), wpPairs.begin() + capK, wpPairs.end(),
                       [](const std::pair<float, float>& a, const std::pair<float, float>& b) {
                         return a.first > b.first;
                       });
      double topWP = 0.0, topW = 0.0;
      for (int k = 0; k < capK; ++k) {
        topWP += (double)wpPairs[k].first;
        topW += (double)wpPairs[k].second;
      }
      mw = (topW > 1e-8) ? (float)(topWP / topW) : 0.0f;
    }

    if ((int)g_st.adaptMSeedHist.size() <= pass) {
      g_st.adaptMSeedHist.resize((size_t)pass + 1, mw);
    }
    g_st.adaptMSeedHist[pass] = mw;
    const float mw0 = g_st.adaptMSeedHist[0];
    const float dmw = mw - mw0;
    const int mStart = std::max(0, pass - 2);
    float mwBar = 0.0f;
    for (int k = mStart; k <= pass; ++k) mwBar += g_st.adaptMSeedHist[k];
    mwBar /= (float)(pass - mStart + 1);
    const float dmwBar = mwBar - mw0;
    if ((int)g_st.adaptMSeedBarHist.size() <= pass) {
      g_st.adaptMSeedBarHist.resize((size_t)pass + 1, mwBar);
    }
    g_st.adaptMSeedBarHist[pass] = mwBar;

    std::vector<SteerState::DiagPairRec> top8;
    float mAltMax = 0.0f;
    if (emitDiag) {
      scanCrossCompDiag(contacts, n, top8, mAltMax);
      SteerState::DiagPassRec dp;
      dp.pass = pass;
      dp.stage = g_st.adaptReleased ? 'B' : 'A';
      dp.clean = (g_st.adaptReleased && g_st.adaptReleasePass >= 0) ? (pass - g_st.adaptReleasePass) : 0;
      dp.mwCap = mw;
      dp.mwRaw = mwRaw;
      dp.mwBar = mwBar;
      dp.mNegMean = mDecoy;
      dp.mNegMax = maxDecoy;
      dp.mAltMax = mAltMax;
      g_st.diagPasses.push_back(dp);
      if (pass == 0) g_st.diagKf0 = top8;
    }

    const char* stopCode = nullptr;
    if (!g_st.adaptReleased) {
      const float gBar = (pass >= 3) ? (g_st.adaptMSeedHist[pass] - g_st.adaptMSeedHist[pass - 3]) / 3.0f : 9.99f;
      if (pass >= 3) {
        fprintf(stderr, "[steer-adaptive] pass=%d/%d stage=A mw=%.3f mw_raw=%.3f mw0=%.3f dmw=%.3f mw_bar=%.3f dmw_bar=%.3f g_bar=%.4f (%zu pairs cap=%d)\n",
                pass, lastPass, mw, mwRaw, mw0, dmw, mwBar, dmwBar, gBar, g_st.posIdx.size(), g_st.adaptEffCap);
      } else {
        fprintf(stderr, "[steer-adaptive] pass=%d/%d stage=A mw=%.3f mw_raw=%.3f mw0=%.3f dmw=%.3f mw_bar=%.3f dmw_bar=%.3f g_bar=NA (%zu pairs cap=%d)\n",
                pass, lastPass, mw, mwRaw, mw0, dmw, mwBar, dmwBar, g_st.posIdx.size(), g_st.adaptEffCap);
      }
      const bool earlyRel = (pass >= 3 && pass < 10 && gBar <= 0.015f && mw >= 0.12f && (dmw >= 0.05f || mw >= 0.20f));
      const bool exhSplit = ((pass >= 10 && gBar <= 0.005f) || pass == 12);
      if (earlyRel) {
        g_cfg.bias2dPassHi = pass;
        g_st.adaptReleased = true;
        g_st.adaptReleasePass = pass;
        g_st.adaptReleaseMSeed = mw;
        if (emitDiag) g_st.diagKfPStar = top8;
        if (c.adaptRevertSnap) g_st.adaptRevertAction = 1;
        if (g_st.dBias2dPassHi) {
          int hi = pass;
          cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
        }
        fprintf(stderr, "[steer-adaptive] RELEASED_PLATEAU pass=%d mw=%.3f dmw=%.3f g_bar=%.4f reason=early\n",
                pass, mw, dmw, gBar);
      } else if (exhSplit) {
        if (mwBar < 0.12f && dmwBar <= 0.015f) {
          g_st.adaptStopNow = true;
          g_st.adaptAborted = true;
          stopCode = "ABORT_NOISE";
          fprintf(stderr, "[steer-adaptive] ABORT_NOISE pass=%d mw=%.3f dmw_bar=%.4f g_bar=%.4f\n",
                  pass, mw, dmwBar, gBar);
        } else {
          g_cfg.bias2dPassHi = pass;
          g_st.adaptReleased = true;
          g_st.adaptReleasePass = pass;
          g_st.adaptReleaseMSeed = mw;
          if (emitDiag) g_st.diagKfPStar = top8;
          if (c.adaptRevertSnap) g_st.adaptRevertAction = 1;
          if (g_st.dBias2dPassHi) {
            int hi = pass;
            cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
          }
          fprintf(stderr, "[steer-adaptive] RELEASED_PLATEAU pass=%d mw=%.3f dmw_bar=%.4f g_bar=%.4f reason=split\n",
                  pass, mw, dmwBar, gBar);
        }
      }
    } else {
      const int cleanCnt = pass - g_st.adaptReleasePass;
      fprintf(stderr, "[steer-adaptive] pass=%d/%d stage=B clean=%d mw=%.3f mw_bar=%.3f peak=%.3f\n",
              pass, lastPass, cleanCnt, mw, mwBar, g_st.adaptReleaseMSeed);
      if (cleanCnt >= 4 && (mwBar < 0.5f * g_st.adaptReleaseMSeed || mwBar < 0.05f)) {
        g_st.adaptStopNow = true;
        if (c.adaptRevertSnap) g_st.adaptRevertAction = 2;
        else g_st.adaptAborted = true;
        stopCode = "SNAPBACK";
        fprintf(stderr, "[steer-adaptive] SNAPBACK pass=%d mw_bar=%.3f peak=%.3f revert=%d\n",
                pass, mwBar, g_st.adaptReleaseMSeed, c.adaptRevertSnap);
      } else if (cleanCnt >= 6) {
        const float dmBar = (pass >= 3) ? fabsf(mwBar - g_st.adaptMSeedBarHist[pass - 3]) : 9.99f;
        if (dmBar < 0.015f || cleanCnt >= 12) {
          g_st.adaptStopNow = true;
          stopCode = "CONVERGED_PLATEAU";
          fprintf(stderr, "[steer-adaptive] CONVERGED_PLATEAU pass=%d clean=%d mw_bar=%.3f dm_bar=%.4f\n",
                  pass, cleanCnt, mwBar, dmBar);
        }
      }
    }
    if (emitDiag && (stopCode != nullptr || pass >= lastPass)) {
      g_st.diagKfRStop = top8;
      writeThermostatDiagJson(pass, stopCode ? stopCode : "CAP");
    }
    return;
  }

  // Mode 2: Two-Stage Rolling-Average Plateau Thermostat
  if (c.adaptMode == "plateau") {
    if ((int)g_st.adaptMSeedHist.size() <= pass) {
      g_st.adaptMSeedHist.resize((size_t)pass + 1, mSeed);
    }
    g_st.adaptMSeedHist[pass] = mSeed;

    if (!g_st.adaptReleased) {
      const float gBar = (pass >= 3) ? (g_st.adaptMSeedHist[pass] - g_st.adaptMSeedHist[pass - 3]) / 3.0f : 9.99f;
      if (pass >= 3) {
        fprintf(stderr, "[steer-adaptive] pass=%d/%d stage=A m_seed=%.3f (%zu pairs) m_decoy=%.3f (%zu pairs) g_bar=%.4f\n",
                pass, lastPass, mSeed, g_st.posIdx.size(), mDecoy, g_st.negIdx.size(), gBar);
      } else {
        fprintf(stderr, "[steer-adaptive] pass=%d/%d stage=A m_seed=%.3f (%zu pairs) m_decoy=%.3f (%zu pairs) g_bar=NA\n",
                pass, lastPass, mSeed, g_st.posIdx.size(), mDecoy, g_st.negIdx.size());
      }
      const bool abortHit = c.adaptRevertSnap
          ? (pass >= 10 && mSeed < 0.015f && gBar <= 0.002f)
          : (pass >= 4 && mSeed < 0.05f && gBar <= 0.01f);
      if (abortHit) {
        g_st.adaptStopNow = true;
        g_st.adaptAborted = true;
        fprintf(stderr, "[steer-adaptive] ABORT_NOISE pass=%d m_seed=%.3f g_bar=%.4f\n",
                pass, mSeed, gBar);
      } else if (pass >= 3 && gBar <= 0.015f && mSeed >= 0.12f) {
        g_cfg.bias2dPassHi = pass;
        g_st.adaptReleased = true;
        g_st.adaptReleasePass = pass;
        g_st.adaptReleaseMSeed = mSeed;
        if (c.adaptRevertSnap) g_st.adaptRevertAction = 1;
        if (g_st.dBias2dPassHi) {
          int hi = pass;
          cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
        }
        fprintf(stderr, "[steer-adaptive] RELEASED_PLATEAU pass=%d m_seed=%.3f g_bar=%.4f\n",
                pass, mSeed, gBar);
        fprintf(stderr, "[steer-adaptive] RELEASED at pass=%d -> clean passes %d..%d!\n",
                pass, pass + 1, lastPass);
      }
    } else {
      double dpSum = 0.0;
      size_t dpCnt = 0;
      if (g_st.adaptPrevCp.size() == totalElems) {
        for (int i = 0; i < n; ++i) {
          const size_t rowOff = (size_t)i * (size_t)n;
          for (int j = i + 5; j < n; ++j) {
            const size_t idx = rowOff + (size_t)j;
            const float curV = contacts[idx];
            const float prevV = g_st.adaptPrevCp[idx];
            if (curV > 0.05f || prevV > 0.05f) {
              dpSum += (double)fabsf(curV - prevV);
              ++dpCnt;
            }
          }
        }
      }
      const float dp = (dpCnt > 0) ? (float)(dpSum / (double)dpCnt) : 0.0f;
      g_st.adaptDpHist.push_back(dp);
      const size_t dLen = g_st.adaptDpHist.size();
      const size_t dStart = (dLen >= 3) ? (dLen - 3) : 0;
      float dpBar = 0.0f;
      for (size_t k = dStart; k < dLen; ++k) dpBar += g_st.adaptDpHist[k];
      dpBar /= (float)(dLen - dStart);

      const int mStart = std::max(0, pass - 2);
      float mSeedBar = 0.0f;
      for (int k = mStart; k <= pass; ++k) mSeedBar += g_st.adaptMSeedHist[k];
      mSeedBar /= (float)(pass - mStart + 1);
      if ((int)g_st.adaptMSeedBarHist.size() <= pass) {
        g_st.adaptMSeedBarHist.resize((size_t)pass + 1, mSeedBar);
      }
      g_st.adaptMSeedBarHist[pass] = mSeedBar;

      const int cleanCnt = pass - g_st.adaptReleasePass;
      fprintf(stderr, "[steer-adaptive] pass=%d/%d stage=B clean=%d m_seed=%.3f m_seed_bar=%.3f dp=%.4f dp_bar=%.4f\n",
              pass, lastPass, cleanCnt, mSeed, mSeedBar, dp, dpBar);
      if (c.adaptRevertSnap) {
        if (cleanCnt >= 4 && (mSeedBar < 0.5f * g_st.adaptReleaseMSeed || mSeedBar < 0.05f)) {
          g_st.adaptStopNow = true;
          if (c.adaptRevertSnap) g_st.adaptRevertAction = 2;
          else g_st.adaptAborted = true;
          fprintf(stderr, "[steer-adaptive] SNAPBACK pass=%d m_seed_bar=%.3f peak=%.3f revert=%d\n",
                  pass, mSeedBar, g_st.adaptReleaseMSeed, c.adaptRevertSnap);
        } else if (cleanCnt >= 6) {
          const float dmBar = (pass >= 3) ? fabsf(mSeedBar - g_st.adaptMSeedBarHist[pass - 3]) : 9.99f;
          if (dmBar < 0.015f || cleanCnt >= 12) {
            g_st.adaptStopNow = true;
            fprintf(stderr, "[steer-adaptive] CONVERGED_PLATEAU pass=%d clean=%d dp_bar=%.4f m_seed_bar=%.3f dm_bar=%.4f\n",
                    pass, cleanCnt, dpBar, mSeedBar, dmBar);
          }
        }
      } else if (cleanCnt >= 4) {
        if (dpBar < 0.015f) {
          g_st.adaptStopNow = true;
          fprintf(stderr, "[steer-adaptive] CONVERGED_PLATEAU pass=%d clean=%d dp_bar=%.4f m_seed_bar=%.3f\n",
                  pass, cleanCnt, dpBar, mSeedBar);
        } else if (mSeedBar < 0.05f) {
          g_st.adaptStopNow = true;
          fprintf(stderr, "[steer-adaptive] SNAPBACK pass=%d m_seed_bar=%.3f\n", pass, mSeedBar);
        }
      }
    }

    if (g_st.adaptPrevCp.size() != totalElems) g_st.adaptPrevCp.resize(totalElems);
    std::memcpy(g_st.adaptPrevCp.data(), contacts, totalElems * sizeof(float));
    return;
  }

  // Mode 3: Legacy threshold-crossing mode (Arms G & H)
  fprintf(stderr, "[steer-adaptive] pass=%d/%d m_seed=%.3f (%zu pairs) m_decoy=%.3f (%zu pairs)\n",
          pass, lastPass, mSeed, g_st.posIdx.size(), mDecoy, g_st.negIdx.size());
  if (pass >= c.adaptMinPass && !g_st.adaptReleased) {
    const bool seedOk = g_st.posIdx.empty() || (mSeed >= c.adaptSeedThresh);
    const bool fenceOk = g_st.negIdx.empty() || (mDecoy <= c.adaptFenceMax);
    if (seedOk && fenceOk) {
      g_cfg.bias2dPassHi = pass;
      g_st.adaptReleased = true;
      g_st.adaptReleasePass = pass;
      if (g_st.dBias2dPassHi) {
        int hi = pass;
        cudaMemcpyAsync(g_st.dBias2dPassHi, &hi, sizeof(int), cudaMemcpyHostToDevice, stream);
      }
      fprintf(stderr, "[steer-adaptive] RELEASED at pass=%d -> clean passes %d..%d!\n",
              pass, pass + 1, lastPass);
    }
  }
}

} // extern "C"
