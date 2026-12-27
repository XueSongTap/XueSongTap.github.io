/*
 * Diffusion & Flow Matching Unified Math Engine
 * Zero-dependency plain JS IIFE (compatible with both http:// and file://).
 * Attaches window.DFMEngine (and globalThis.DFMEngine / module.exports for Node tests).
 *
 * Implements exact analytical math matching:
 *   _posts/2026/12/2026-12-13-diffusion-flow-matching-unified-math.md
 */
(function (root) {
  'use strict';

  var TWO_PI = 2 * Math.PI;
  var HALF_PI = Math.PI / 2;
  var EPS_T = 1e-4;

  /* =========================================================================
   * 0. Deterministic Seeded PRNG (Mulberry32 + Box-Muller) & Helpers
   * ========================================================================= */

  function clamp(val, lo, hi) {
    return val < lo ? lo : val > hi ? hi : val;
  }

  /**
   * Create a deterministic seeded PRNG with uniform [0, 1) and standard normal N(0, 1).
   * @param {number} [seed=42]
   */
  function createRng(seed) {
    var s = (typeof seed === 'number' && isFinite(seed) ? Math.floor(seed) : 42) >>> 0;
    if (s === 0) s = 0x9e3779b9;
    var spare = null;

    function next() {
      s = (s + 0x6d2b79f5) >>> 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    function randn() {
      if (spare !== null) {
        var out = spare;
        spare = null;
        return out;
      }
      var u1 = Math.max(next(), 1e-12);
      var u2 = next();
      var r = Math.sqrt(-2 * Math.log(u1));
      var theta = TWO_PI * u2;
      spare = r * Math.sin(theta);
      return r * Math.cos(theta);
    }

    return {
      next: next,
      randn: randn
    };
  }

  /**
   * Numerically stable log(1 + exp(x)).
   */
  function log1pExp(x) {
    if (x > 35) return x;
    if (x < -35) return Math.exp(x);
    return Math.log(1 + Math.exp(x));
  }

  /* =========================================================================
   * 1. Schedule & SNR Unifier (§1.3)
   * ========================================================================= */

  // Precompute Ho et al. (2020) discrete DDPM linear schedule: N = 1000, beta in [1e-4, 0.02]
  var DDPM_STEPS = 1000;
  var DDPM_BETA_START = 1e-4;
  var DDPM_BETA_END = 0.02;
  var DDPM_LOG_ALPHA_BAR = new Float64Array(DDPM_STEPS + 1);
  var DDPM_ALPHA_BAR = new Float64Array(DDPM_STEPS + 1);
  (function initDdpmTables() {
    DDPM_LOG_ALPHA_BAR[0] = 0;
    DDPM_ALPHA_BAR[0] = 1;
    var acc = 0;
    for (var n = 1; n <= DDPM_STEPS; n++) {
      var betaN = DDPM_BETA_START + ((n - 1) / (DDPM_STEPS - 1)) * (DDPM_BETA_END - DDPM_BETA_START);
      acc += Math.log(1 - betaN);
      DDPM_LOG_ALPHA_BAR[n] = acc;
      DDPM_ALPHA_BAR[n] = Math.exp(acc);
    }
  })();

  // Classic Song et al. (2021) VP-SDE linear drift schedule: b(t) = b0 + (b1 - b0) * t
  var VPSDE_B0 = 0.1;
  var VPSDE_B1 = 20.0;

  function evalDdpmAlphaBar(n) {
    var nc = clamp(n, 0, DDPM_STEPS);
    var lo = Math.floor(nc);
    var hi = Math.min(lo + 1, DDPM_STEPS);
    var frac = nc - lo;
    var logAb = DDPM_LOG_ALPHA_BAR[lo] * (1 - frac) + DDPM_LOG_ALPHA_BAR[hi] * frac;
    return Math.exp(logAb);
  }

  function invertDdpmLogAlphaBar(targetLogAb) {
    if (targetLogAb >= 0) return { n: 0, clamped: targetLogAb > 0 };
    var minLogAb = DDPM_LOG_ALPHA_BAR[DDPM_STEPS];
    if (targetLogAb <= minLogAb) {
      return { n: DDPM_STEPS, clamped: targetLogAb < minLogAb };
    }
    var lo = 0;
    var hi = DDPM_STEPS;
    while (hi - lo > 1) {
      var mid = (lo + hi) >> 1;
      if (DDPM_LOG_ALPHA_BAR[mid] >= targetLogAb) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    var l0 = DDPM_LOG_ALPHA_BAR[lo];
    var l1 = DDPM_LOG_ALPHA_BAR[hi];
    var frac = l0 === l1 ? 0 : (l0 - targetLogAb) / (l0 - l1);
    return { n: lo + clamp(frac, 0, 1), clamped: false };
  }

  var SCHEDULES = {
    condot: {
      id: 'condot',
      name: 'MIT 6.S184 (CondOT) / Rectified Flow',
      shortName: 'MIT CondOT',
      paramName: 't',
      paramRange: [0, 1],
      dataEnd: 't = 1',
      noiseEnd: 't = 0',
      dataAtOne: true,
      xtFormula: 't·z + (1 − t)·ε',
      alphaFormula: 't',
      betaFormula: '1 − t',
      color: '#2563eb'
    },
    sd3: {
      id: 'sd3',
      name: 'SD3 / Flux（反向 Rectified Flow）',
      shortName: 'SD3 / Flux',
      paramName: 't',
      paramRange: [0, 1],
      dataEnd: 't = 0',
      noiseEnd: 't = 1',
      dataAtOne: false,
      xtFormula: '(1 − t)·x₀ + t·ε',
      alphaFormula: '1 − t',
      betaFormula: 't',
      color: '#7c3aed'
    },
    ddpm: {
      id: 'ddpm',
      name: 'DDPM（离散线性 VP, N=1000）',
      shortName: 'DDPM',
      paramName: 'n',
      paramRange: [0, DDPM_STEPS],
      dataEnd: 'n = 0',
      noiseEnd: 'n = 1000',
      dataAtOne: false,
      xtFormula: '√ᾱₙ·x₀ + √(1 − ᾱₙ)·ε',
      alphaFormula: '√ᾱₙ',
      betaFormula: '√(1 − ᾱₙ)',
      color: '#0f9d68'
    },
    vpsde: {
      id: 'vpsde',
      name: 'VP SDE（Song et al.）',
      shortName: 'VP SDE',
      paramName: 't',
      paramRange: [0, 1],
      dataEnd: 't = 0',
      noiseEnd: 't = 1',
      dataAtOne: false,
      xtFormula: 'e^(−½∫b)·x₀ + √(1 − α²)·ε',
      alphaFormula: 'exp(−½∫₀ᵗ b(s)ds)',
      betaFormula: '√(1 − α²)',
      color: '#d97706'
    },
    edm: {
      id: 'edm',
      name: 'VE SDE / EDM（Karras et al.）',
      shortName: 'VE / EDM',
      paramName: 'σ',
      paramRange: [0.002, 80],
      dataEnd: 'σ = 0',
      noiseEnd: 'σ → ∞',
      dataAtOne: false,
      xtFormula: 'x₀ + σ·ε',
      alphaFormula: '1',
      betaFormula: 'σ',
      color: '#dc2626'
    }
  };

  var SCHEME_ORDER = ['condot', 'sd3', 'ddpm', 'vpsde', 'edm'];

  var SNR_PRESETS = [
    { id: 'heavy_noise', label: '极高噪', logSnr: -5.0, desc: '几乎纯噪声，σ_eq ≈ 12.2' },
    { id: 'noisy', label: '偏高噪', logSnr: -2.0, desc: '轮廓初现，σ_eq ≈ 2.72' },
    { id: 'balanced', label: '信噪均衡', logSnr: 0.0, desc: 'α = β，SNR = 1，σ_eq = 1' },
    { id: 'clear', label: '偏清晰', logSnr: 2.0, desc: '主体明确，σ_eq ≈ 0.368' },
    { id: 'near_data', label: '近原图', logSnr: 5.0, desc: '高频微调，σ_eq ≈ 0.082' }
  ];

  function buildScheduleMetrics(schemeId, param, alpha, beta, alphaDot, betaDot, clamped) {
    var safeAlpha = Math.max(alpha, 1e-12);
    var safeBeta = Math.max(beta, 1e-12);
    var snr = (safeAlpha * safeAlpha) / (safeBeta * safeBeta);
    var logSnr = Math.log(snr);
    var sigmaEq = safeBeta / safeAlpha;
    var inputScaleToVE = 1 / safeAlpha;
    var meta = SCHEDULES[schemeId];
    var paramFormatted;
    if (schemeId === 'ddpm') {
      paramFormatted = 'n = ' + Math.round(param) + ' / ' + DDPM_STEPS;
    } else if (schemeId === 'edm') {
      paramFormatted = 'σ = ' + (param >= 10 ? param.toFixed(2) : param >= 1 ? param.toFixed(3) : param.toFixed(4));
    } else {
      paramFormatted = 't = ' + param.toFixed(4);
    }

    return {
      schemeId: schemeId,
      name: meta.name,
      shortName: meta.shortName,
      color: meta.color,
      paramName: meta.paramName,
      param: param,
      stepInt: schemeId === 'ddpm' ? Math.round(param) : null,
      paramFormatted: paramFormatted,
      dataEnd: meta.dataEnd,
      noiseEnd: meta.noiseEnd,
      dataAtOne: meta.dataAtOne,
      xtFormula: meta.xtFormula,
      alpha: alpha,
      beta: beta,
      alphaDot: alphaDot,
      betaDot: betaDot,
      snr: snr,
      logSnr: logSnr,
      sigmaEq: sigmaEq,
      inputScaleToVE: inputScaleToVE,
      clamped: Boolean(clamped)
    };
  }

  /**
   * Evaluate a schedule scheme at native coordinate u.
   * @param {'condot'|'sd3'|'ddpm'|'vpsde'|'edm'} schemeId
   * @param {number} u
   */
  function evalSchedule(schemeId, u) {
    var id = SCHEDULES[schemeId] ? schemeId : 'condot';
    var alpha, beta, alphaDot, betaDot, param;

    if (id === 'condot') {
      param = clamp(u, 0, 1);
      alpha = param;
      beta = 1 - param;
      alphaDot = 1;
      betaDot = -1;
    } else if (id === 'sd3') {
      param = clamp(u, 0, 1);
      alpha = 1 - param;
      beta = param;
      alphaDot = -1;
      betaDot = 1;
    } else if (id === 'ddpm') {
      param = clamp(u, 0, DDPM_STEPS);
      var ab = evalDdpmAlphaBar(param);
      alpha = Math.sqrt(ab);
      beta = Math.sqrt(Math.max(0, 1 - ab));
      // Finite-difference derivative w.r.t. normalized step u / N
      var h = 0.5;
      var abLo = evalDdpmAlphaBar(Math.max(0, param - h));
      var abHi = evalDdpmAlphaBar(Math.min(DDPM_STEPS, param + h));
      var span = Math.min(DDPM_STEPS, param + h) - Math.max(0, param - h);
      alphaDot = span > 0 ? ((Math.sqrt(abHi) - Math.sqrt(abLo)) / span) * DDPM_STEPS : 0;
      betaDot =
        span > 0
          ? ((Math.sqrt(Math.max(0, 1 - abHi)) - Math.sqrt(Math.max(0, 1 - abLo))) / span) * DDPM_STEPS
          : 0;
    } else if (id === 'vpsde') {
      param = clamp(u, 0, 1);
      var B = VPSDE_B0 * param + 0.5 * (VPSDE_B1 - VPSDE_B0) * param * param;
      var bt = VPSDE_B0 + (VPSDE_B1 - VPSDE_B0) * param;
      alpha = Math.exp(-0.5 * B);
      beta = Math.sqrt(Math.max(0, 1 - alpha * alpha));
      alphaDot = -0.5 * bt * alpha;
      betaDot = beta > 1e-12 ? (0.5 * bt * alpha * alpha) / beta : 0;
    } else {
      // edm / VE SDE
      param = Math.max(0, u);
      alpha = 1;
      beta = param;
      alphaDot = 0;
      betaDot = 1;
    }

    return buildScheduleMetrics(id, param, alpha, beta, alphaDot, betaDot, false);
  }

  /**
   * Align ALL 5 paper schemes by exact log-SNR = ln(alpha^2 / beta^2).
   * @param {number} logSnr
   */
  function alignByLogSNR(logSnr) {
    var lam = clamp(typeof logSnr === 'number' && isFinite(logSnr) ? logSnr : 0, -10, 10);
    var snr = Math.exp(lam);
    var sigmaEq = Math.exp(-0.5 * lam);

    // 1. CondOT: alpha/beta = t/(1-t) = exp(lam/2) => t = sigmoid(lam/2)
    var tCondot = 1 / (1 + Math.exp(-0.5 * lam));
    var condot = evalSchedule('condot', tCondot);

    // 2. SD3: (1-t)/t = exp(lam/2) => t = sigmoid(-lam/2)
    var tSd3 = 1 / (1 + Math.exp(0.5 * lam));
    var sd3 = evalSchedule('sd3', tSd3);

    // 3. DDPM: alpha_bar = 1 / (1 + exp(-lam)) => log(alpha_bar) = -log1pExp(-lam)
    var targetLogAb = -log1pExp(-lam);
    var ddpmInv = invertDdpmLogAlphaBar(targetLogAb);
    var ddpm = evalSchedule('ddpm', ddpmInv.n);
    ddpm.clamped = ddpmInv.clamped;

    // 4. VP SDE: B(t) = -log(alpha^2) = log1pExp(-lam)
    // Solve 0.5*(b1 - b0)*t^2 + b0*t - B = 0
    var targetB = log1pExp(-lam);
    var maxB = VPSDE_B0 + 0.5 * (VPSDE_B1 - VPSDE_B0);
    var vpClamped = targetB > maxB;
    var disc = VPSDE_B0 * VPSDE_B0 + 2 * (VPSDE_B1 - VPSDE_B0) * targetB;
    var tVpRaw = (-VPSDE_B0 + Math.sqrt(Math.max(0, disc))) / (VPSDE_B1 - VPSDE_B0);
    var vpsde = evalSchedule('vpsde', clamp(tVpRaw, 0, 1));
    vpsde.clamped = vpClamped;

    // 5. VE SDE / EDM: alpha = 1, beta = sigma = exp(-lam/2)
    var edm = evalSchedule('edm', sigmaEq);

    var byId = {
      condot: condot,
      sd3: sd3,
      ddpm: ddpm,
      vpsde: vpsde,
      edm: edm
    };

    var schemes = SCHEME_ORDER.map(function (id) {
      return byId[id];
    });

    return {
      logSnr: lam,
      snr: snr,
      sigmaEq: sigmaEq,
      schemes: schemes,
      byId: byId
    };
  }

  /**
   * Evaluate MIT-convention schedule (t=0 pure noise -> t=1 clean data) for Screen 1/2/3.
   * Supports 'condot' (alpha=t, beta=1-t) and 'vp' (cosine VP: alpha=sin(pi*t/2), beta=cos(pi*t/2)).
   * @param {'condot'|'vp'} scheduleId
   * @param {number} t
   */
  function evalMitSchedule(scheduleId, t) {
    var id = scheduleId === 'vp' ? 'vp' : 'condot';
    var tc = clamp(typeof t === 'number' && isFinite(t) ? t : 0.5, EPS_T, 1 - EPS_T);
    var alpha, beta, alphaDot, betaDot;

    if (id === 'vp') {
      var angle = HALF_PI * tc;
      alpha = Math.sin(angle);
      beta = Math.cos(angle);
      alphaDot = HALF_PI * beta;
      betaDot = -HALF_PI * alpha;
    } else {
      alpha = tc;
      beta = 1 - tc;
      alphaDot = 1;
      betaDot = -1;
    }

    var d_t = alphaDot / alpha;
    var c_t = d_t * beta * beta - betaDot * beta;
    var snr = (alpha * alpha) / (beta * beta);

    return {
      scheduleId: id,
      t: tc,
      alpha: alpha,
      beta: beta,
      alphaDot: alphaDot,
      betaDot: betaDot,
      c_t: c_t,
      d_t: d_t,
      snr: snr,
      logSnr: Math.log(snr),
      sigmaEq: beta / alpha
    };
  }

  /**
   * Compute all 4 equivalent conditional prediction targets (§1.3) in MIT time t in (0, 1).
   * Supports scalar numbers OR 2D {x, y} vectors for z and eps.
   * @param {number|{x:number,y:number}} z
   * @param {number|{x:number,y:number}} eps
   * @param {number} t
   * @param {'condot'|'vp'} [scheduleId='condot']
   */
  function computeFourTargets(z, eps, t, scheduleId) {
    var sched = evalMitSchedule(scheduleId || 'condot', t);
    var a = sched.alpha;
    var b = sched.beta;
    var ad = sched.alphaDot;
    var bd = sched.betaDot;
    var ct = sched.c_t;
    var dt = sched.d_t;

    var isVec = z !== null && typeof z === 'object' && typeof z.x === 'number';

    if (!isVec) {
      var zv = typeof z === 'number' ? z : 1.5;
      var ev = typeof eps === 'number' ? eps : -0.8;
      var xt = a * zv + b * ev;
      var score = -ev / b;
      var scoreAlt = -(xt - a * zv) / (b * b);
      var velocity = ad * zv + bd * ev;
      var velocityAlt = ad * zv + (bd / b) * (xt - a * zv);
      var velocityFromScore = ct * score + dt * xt;
      var scoreFromVelocity = (velocity - dt * xt) / ct;
      var zFromEps = (xt - b * ev) / a;
      var epsFromZ = (xt - a * zv) / b;

      var maxConversionError = Math.max(
        Math.abs(score - scoreAlt),
        Math.abs(velocity - velocityAlt),
        Math.abs(velocity - velocityFromScore),
        Math.abs(score - scoreFromVelocity),
        Math.abs(zv - zFromEps),
        Math.abs(ev - epsFromZ)
      );

      return {
        scheduleId: sched.scheduleId,
        t: sched.t,
        alpha: a,
        beta: b,
        alphaDot: ad,
        betaDot: bd,
        c_t: ct,
        d_t: dt,
        snr: sched.snr,
        logSnr: sched.logSnr,
        sigmaEq: sched.sigmaEq,
        xt: xt,
        eps: ev,
        z: zv,
        score: score,
        velocity: velocity,
        conversions: {
          zFromEps: zFromEps,
          epsFromZ: epsFromZ,
          velocityFromScore: velocityFromScore,
          scoreFromVelocity: scoreFromVelocity,
          maxConversionError: maxConversionError
        }
      };
    }

    // 2D vector mode
    var xtVec = { x: a * z.x + b * eps.x, y: a * z.y + b * eps.y };
    var scoreVec = { x: -eps.x / b, y: -eps.y / b };
    var velVec = { x: ad * z.x + bd * eps.x, y: ad * z.y + bd * eps.y };
    var velFromScoreVec = { x: ct * scoreVec.x + dt * xtVec.x, y: ct * scoreVec.y + dt * xtVec.y };
    var scoreFromVelVec = { x: (velVec.x - dt * xtVec.x) / ct, y: (velVec.y - dt * xtVec.y) / ct };
    var zFromEpsVec = { x: (xtVec.x - b * eps.x) / a, y: (xtVec.y - b * eps.y) / a };
    var epsFromZVec = { x: (xtVec.x - a * z.x) / b, y: (xtVec.y - a * z.y) / b };

    var err2d = Math.max(
      Math.hypot(velVec.x - velFromScoreVec.x, velVec.y - velFromScoreVec.y),
      Math.hypot(scoreVec.x - scoreFromVelVec.x, scoreVec.y - scoreFromVelVec.y),
      Math.hypot(z.x - zFromEpsVec.x, z.y - zFromEpsVec.y),
      Math.hypot(eps.x - epsFromZVec.x, eps.y - epsFromZVec.y)
    );

    return {
      scheduleId: sched.scheduleId,
      t: sched.t,
      alpha: a,
      beta: b,
      alphaDot: ad,
      betaDot: bd,
      c_t: ct,
      d_t: dt,
      snr: sched.snr,
      logSnr: sched.logSnr,
      sigmaEq: sched.sigmaEq,
      xt: xtVec,
      eps: { x: eps.x, y: eps.y },
      z: { x: z.x, y: z.y },
      score: scoreVec,
      velocity: velVec,
      conversions: {
        zFromEps: zFromEpsVec,
        epsFromZ: epsFromZVec,
        velocityFromScore: velFromScoreVec,
        scoreFromVelocity: scoreFromVelVec,
        maxConversionError: err2d
      }
    };
  }

  /* =========================================================================
   * 2. Forward Noising 3-View Simulator (§1.1 - §1.2, Screen 1)
   * ========================================================================= */

  /**
   * Generate synchronized 3-view forward noising paths for the SAME (z, eps) and
   * SAME single-time Gaussian marginal p_t(x | z) = N(alpha_t * z, beta_t^2):
   *   1. Forward SDE (fresh independent Gaussian noise every step, Brownian-like path)
   *   2. Gaussian Interpolant / CondOT (shared endpoint eps, straight/smooth curve)
   *   3. Probability Path (Gaussian marginal density slice params at every t in [0, 1])
   *
   * Convention: forward noising parameter t in [0, 1] runs from clean data z (t=0)
   * to pure noise eps (t=1), matching the §1.2 diagram (z ---> eps).
   * Each point also carries `mitT = 1 - t` for MIT-time cross-reference.
   *
   * @param {number} [seed=42]
   * @param {number} [steps=80]
   * @param {{ schedule?: 'condot'|'vpsde', z?: number, z2d?: {x:number,y:number}, bundleCount?: number }} [options]
   */
  function generateForwardViews(seed, steps, options) {
    var opts = options || {};
    var schedule = opts.schedule === 'vpsde' ? 'vpsde' : 'condot';
    var nSteps = Math.max(10, Math.min(400, Math.floor(steps || 80)));
    var bundleCount = Math.max(1, Math.min(12, Math.floor(opts.bundleCount || 5)));
    var rng = createRng(seed === undefined ? 42 : seed);

    var z = typeof opts.z === 'number' && isFinite(opts.z) ? opts.z : 1.6;
    var z2d = opts.z2d && typeof opts.z2d.x === 'number' ? opts.z2d : { x: z, y: 1.15 };

    // Primary endpoint noise (1D & 2D)
    var eps = rng.randn();
    var eps2d = { x: eps, y: rng.randn() };

    function evalForwardCoeff(tForward) {
      var tf = clamp(tForward, 0, 1);
      if (schedule === 'vpsde') {
        var B = VPSDE_B0 * tf + 0.5 * (VPSDE_B1 - VPSDE_B0) * tf * tf;
        var a = Math.exp(-0.5 * B);
        var b = Math.sqrt(Math.max(0, 1 - a * a));
        return { alpha: a, beta: b };
      }
      // CondOT forward: x_t = (1 - t) * z + t * eps
      return { alpha: 1 - tf, beta: tf };
    }

    var dt = 1 / nSteps;
    // Ornstein-Uhlenbeck rate for exact-marginal Markov SDE under CondOT:
    // U_{k+1} = exp(-gamma*dt)*U_k + sqrt(1 - exp(-2*gamma*dt))*eta_k  =>  U_k ~ N(0, 1) exactly,
    // and X_k = alpha_k * z + beta_k * U_k has EXACT marginal N(alpha_k * z, beta_k^2) at every k!
    var ouGamma = 5.5;
    var ouDecay = Math.exp(-ouGamma * dt);
    var ouNoiseStd = Math.sqrt(Math.max(0, 1 - ouDecay * ouDecay));

    function simulateSingleSdePath(startZ, startZ2d, initNoise1d, initNoise2dY) {
      var xs = new Array(nSteps + 1);
      var ys = new Array(nSteps + 1);

      if (schedule === 'vpsde') {
        // Exact discrete VP-SDE Markov transition:
        // X_{k+1} = (alpha_{k+1}/alpha_k) * X_k + sqrt(1 - (alpha_{k+1}/alpha_k)^2) * eta_k
        var curX = startZ;
        var curY = startZ2d.y;
        xs[0] = curX;
        ys[0] = curY;
        var prevA = 1;
        for (var k = 1; k <= nSteps; k++) {
          var c = evalForwardCoeff(k / nSteps);
          var ak = c.alpha / prevA;
          var sk = Math.sqrt(Math.max(0, 1 - ak * ak));
          curX = ak * curX + sk * rng.randn();
          curY = ak * curY + sk * rng.randn();
          xs[k] = curX;
          ys[k] = curY;
          prevA = c.alpha;
        }
      } else {
        // Exact-marginal Markov SDE for CondOT: X_t = (1-t)*z + t*U_t
        var uX = initNoise1d;
        var uY = initNoise2dY;
        xs[0] = startZ;
        ys[0] = startZ2d.y;
        for (var j = 1; j <= nSteps; j++) {
          uX = ouDecay * uX + ouNoiseStd * rng.randn();
          uY = ouDecay * uY + ouNoiseStd * rng.randn();
          var cf = evalForwardCoeff(j / nSteps);
          xs[j] = cf.alpha * startZ + cf.beta * uX;
          ys[j] = cf.alpha * startZ2d.y + cf.beta * uY;
        }
      }
      return { xs: xs, ys: ys };
    }

    var primarySde = simulateSingleSdePath(z, z2d, rng.randn(), rng.randn());

    var timeGrid = [];
    var sdePath = [];
    var interpPath = [];
    var marginalSlices = [];

    for (var i = 0; i <= nSteps; i++) {
      var tf = i / nSteps;
      var coeff = evalForwardCoeff(tf);
      var mean = coeff.alpha * z;
      var meanY = coeff.alpha * z2d.y;
      var std = coeff.beta;
      var interpX = coeff.alpha * z + coeff.beta * eps;
      var interpY = coeff.alpha * z2d.y + coeff.beta * eps2d.y;

      timeGrid.push(tf);
      sdePath.push({
        step: i,
        t: tf,
        mitT: 1 - tf,
        x: primarySde.xs[i],
        y: primarySde.ys[i]
      });
      interpPath.push({
        step: i,
        t: tf,
        mitT: 1 - tf,
        x: interpX,
        y: interpY
      });
      marginalSlices.push({
        step: i,
        t: tf,
        mitT: 1 - tf,
        alpha: coeff.alpha,
        beta: coeff.beta,
        mean: mean,
        meanY: meanY,
        std: std,
        band1Lo: mean - std,
        band1Hi: mean + std,
        band2Lo: mean - 2 * std,
        band2Hi: mean + 2 * std
      });
    }

    // Additional ensemble trajectories to visually confirm identical marginal spread
    var sdeBundle = [sdePath];
    var interpBundle = [interpPath];
    for (var b = 1; b < bundleCount; b++) {
      var bEps = rng.randn();
      var bEpsY = rng.randn();
      var bSdeRaw = simulateSingleSdePath(z, z2d, rng.randn(), rng.randn());
      var bSde = [];
      var bInterp = [];
      for (var k2 = 0; k2 <= nSteps; k2++) {
        var tf2 = k2 / nSteps;
        var cf2 = evalForwardCoeff(tf2);
        bSde.push({ step: k2, t: tf2, mitT: 1 - tf2, x: bSdeRaw.xs[k2], y: bSdeRaw.ys[k2] });
        bInterp.push({
          step: k2,
          t: tf2,
          mitT: 1 - tf2,
          x: cf2.alpha * z + cf2.beta * bEps,
          y: cf2.alpha * z2d.y + cf2.beta * bEpsY
        });
      }
      sdeBundle.push(bSde);
      interpBundle.push(bInterp);
    }

    function evalSlice(tForward) {
      var tf = clamp(tForward, 0, 1);
      var coeff = evalForwardCoeff(tf);
      var mean = coeff.alpha * z;
      var std = coeff.beta;
      var safeA = Math.max(coeff.alpha, 1e-12);
      var safeB = Math.max(coeff.beta, 1e-12);
      var snr = (safeA * safeA) / (safeB * safeB);

      // Interpolate primary paths linearly between grid samples
      var pos = tf * nSteps;
      var idx0 = Math.min(Math.floor(pos), nSteps);
      var idx1 = Math.min(idx0 + 1, nSteps);
      var frac = pos - idx0;

      var sdeX = sdePath[idx0].x * (1 - frac) + sdePath[idx1].x * frac;
      var sdeY = sdePath[idx0].y * (1 - frac) + sdePath[idx1].y * frac;
      var interpX = coeff.alpha * z + coeff.beta * eps;
      var interpY = coeff.alpha * z2d.y + coeff.beta * eps2d.y;

      return {
        t: tf,
        mitT: 1 - tf,
        alpha: coeff.alpha,
        beta: coeff.beta,
        mean: mean,
        meanY: coeff.alpha * z2d.y,
        std: std,
        snr: snr,
        logSnr: Math.log(snr),
        sdeX: sdeX,
        sdeY: sdeY,
        interpX: interpX,
        interpY: interpY,
        densityAt: function (xVal) {
          var sEff = Math.max(std, 0.035);
          var diff = (xVal - mean) / sEff;
          return Math.exp(-0.5 * diff * diff) / (Math.sqrt(TWO_PI) * sEff);
        }
      };
    }

    return {
      seed: seed === undefined ? 42 : seed,
      steps: nSteps,
      schedule: schedule,
      timeConvention: 'forward', // t=0 is data z, t=1 is noise eps
      z: z,
      z2d: z2d,
      eps: eps,
      eps2d: eps2d,
      sdeEndpoint: sdePath[nSteps].x,
      interpEndpoint: interpPath[nSteps].x,
      timeGrid: timeGrid,
      sdePath: sdePath,
      interpPath: interpPath,
      sdeBundle: sdeBundle,
      interpBundle: interpBundle,
      marginalSlices: marginalSlices,
      evalSlice: evalSlice
    };
  }

  /* =========================================================================
   * 3. Exact 2D Gaussian Mixture Marginal Velocity & Score Engine (Screen 2 & 3)
   * ========================================================================= */

  var MODE_PRESETS = {
    default: [
      { id: 'cat', label: '猫 z₁', shortLabel: '猫', x: -1.8, y: 1.45, weight: 0.5, color: '#2563eb' },
      { id: 'dog', label: '狗 z₂', shortLabel: '狗', x: 1.8, y: -1.35, weight: 0.5, color: '#d97706' }
    ],
    asymmetric: [
      { id: 'cat', label: '猫 z₁ (80%)', shortLabel: '猫', x: -1.8, y: 1.45, weight: 0.8, color: '#2563eb' },
      { id: 'dog', label: '狗 z₂ (20%)', shortLabel: '狗', x: 1.8, y: -1.35, weight: 0.2, color: '#d97706' }
    ],
    three_modes: [
      { id: 'cat', label: '猫 z₁', shortLabel: '猫', x: -1.8, y: 1.45, weight: 1 / 3, color: '#2563eb' },
      { id: 'dog', label: '狗 z₂', shortLabel: '狗', x: 1.8, y: -1.35, weight: 1 / 3, color: '#d97706' },
      { id: 'fox', label: '狐 z₃', shortLabel: '狐', x: -1.55, y: -1.55, weight: 1 / 3, color: '#7c3aed' }
    ]
  };

  function getModePreset(presetId) {
    var list = MODE_PRESETS[presetId] || MODE_PRESETS.default;
    return list.map(function (m) {
      return {
        id: m.id,
        label: m.label,
        shortLabel: m.shortLabel,
        x: m.x,
        y: m.y,
        weight: m.weight,
        color: m.color
      };
    });
  }

  function normalizeModes(modes) {
    var list = Array.isArray(modes) && modes.length > 0 ? modes : MODE_PRESETS.default;
    var sumW = 0;
    for (var i = 0; i < list.length; i++) {
      var w = typeof list[i].weight === 'number' && list[i].weight > 0 ? list[i].weight : 1;
      sumW += w;
    }
    return list.map(function (m, idx) {
      var w = typeof m.weight === 'number' && m.weight > 0 ? m.weight : 1;
      return {
        id: m.id || 'mode_' + idx,
        label: m.label || 'z' + (idx + 1),
        shortLabel: m.shortLabel || m.label || 'z' + (idx + 1),
        x: m.x,
        y: m.y,
        weight: w / sumW,
        color: m.color || '#2563eb'
      };
    });
  }

  /**
   * Exact analytical 2D Gaussian Mixture marginal velocity & score field.
   * Supports exact Dirac modes (modeStd = 0, default) and finite-width Gaussian modes (modeStd > 0).
   *
   * When modeStd = 0 (exact §1.3 & §2):
   *   p_t(x | z_k) = N(alpha_t * z_k, beta_t^2 I)
   *   u_t(x | z_k) = alphaDot_t * z_k + (betaDot_t / beta_t) * (x - alpha_t * z_k)
   *   s_t(x | z_k) = -(x - alpha_t * z_k) / beta_t^2
   *   u_t(x)       = sum_k p_t(z_k | x) * u_t(x | z_k) = c_t * s_t(x) + d_t * x
   *
   * @param {number} x
   * @param {number} y
   * @param {number} t
   * @param {Array} [modes]
   * @param {'condot'|'vp'} [scheduleId='condot']
   * @param {number} [modeStd=0]
   */
  function evalMixtureField(x, y, t, modes, scheduleId, modeStd) {
    var normModes = normalizeModes(modes);
    var sched = evalMitSchedule(scheduleId || 'condot', t);
    var a = sched.alpha;
    var b = sched.beta;
    var ad = sched.alphaDot;
    var bd = sched.betaDot;
    var sigma0 = typeof modeStd === 'number' && modeStd > 0 ? modeStd : 0;

    // Component variance v_t = alpha_t^2 * sigma0^2 + beta_t^2
    // Derivative vDot_t / (2 * v_t) reduces cleanly to betaDot_t / beta_t when sigma0 === 0.
    var v_t = a * a * sigma0 * sigma0 + b * b;
    var halfVdotOverV = sigma0 === 0 ? bd / b : (a * ad * sigma0 * sigma0 + b * bd) / v_t;
    var logNormConst = -Math.log(TWO_PI * v_t);

    var K = normModes.length;
    var logJoint = new Float64Array(K);
    var logLik = new Float64Array(K);
    var maxLogJoint = -Infinity;

    for (var i = 0; i < K; i++) {
      var m = normModes[i];
      var dx = x - a * m.x;
      var dy = y - a * m.y;
      var r2 = dx * dx + dy * dy;
      var ll = logNormConst - 0.5 * (r2 / v_t);
      var lj = Math.log(m.weight) + ll;
      logLik[i] = ll;
      logJoint[i] = lj;
      if (lj > maxLogJoint) maxLogJoint = lj;
    }

    // Log-sum-exp for zero underflow/overflow
    var sumExp = 0;
    for (var j = 0; j < K; j++) {
      sumExp += Math.exp(logJoint[j] - maxLogJoint);
    }
    var logDensity = maxLogJoint + Math.log(sumExp);

    var ux = 0;
    var uy = 0;
    var sx = 0;
    var sy = 0;
    var components = new Array(K);

    for (var k = 0; k < K; k++) {
      var mk = normModes[k];
      var w = Math.exp(logJoint[k] - logDensity);
      var mx = a * mk.x;
      var my = a * mk.y;
      var rx = x - mx;
      var ry = y - my;

      var cux = ad * mk.x + halfVdotOverV * rx;
      var cuy = ad * mk.y + halfVdotOverV * ry;
      var csx = -rx / v_t;
      var csy = -ry / v_t;

      ux += w * cux;
      uy += w * cuy;
      sx += w * csx;
      sy += w * csy;

      components[k] = {
        id: mk.id,
        label: mk.label,
        shortLabel: mk.shortLabel,
        color: mk.color,
        x: mk.x,
        y: mk.y,
        priorWeight: mk.weight,
        posterior: w,
        logLik: logLik[k],
        meanX: mx,
        meanY: my,
        condU: { x: cux, y: cuy },
        condScore: { x: csx, y: csy }
      };
    }

    // Posterior trace variance: E[||u_t(x|z) - u_t(x)||^2 | x]
    var posteriorVar = 0;
    for (var p = 0; p < K; p++) {
      var comp = components[p];
      var dux = comp.condU.x - ux;
      var duy = comp.condU.y - uy;
      posteriorVar += comp.posterior * (dux * dux + duy * duy);
    }

    // Exact linear identity u_t(x) = c_t * s_t(x) + d_t * x (holds when sigma0 === 0,
    // and generalized c_eff = (ad/a)*v_t - halfVdotOverV*v_t when sigma0 > 0)
    var dEff = ad / a;
    var cEff = sigma0 === 0 ? sched.c_t : dEff * v_t - halfVdotOverV * v_t;
    var uFromScore = {
      x: cEff * sx + dEff * x,
      y: cEff * sy + dEff * y
    };
    var scoreConversionError = Math.hypot(ux - uFromScore.x, uy - uFromScore.y);

    return {
      x: x,
      y: y,
      t: sched.t,
      scheduleId: sched.scheduleId,
      alpha: a,
      beta: b,
      alphaDot: ad,
      betaDot: bd,
      variance: v_t,
      c_t: cEff,
      d_t: dEff,
      logDensity: logDensity,
      density: Math.exp(logDensity),
      marginalU: { x: ux, y: uy },
      marginalScore: { x: sx, y: sy },
      uFromScore: uFromScore,
      scoreConversionError: scoreConversionError,
      posteriorVar: posteriorVar,
      components: components
    };
  }

  /**
   * Exact §2.1 Variance Decomposition:
   *   E[||u - Y||^2 | x] = ||u - Ybar||^2 - 2*E[(u - Ybar)^T (Y - Ybar) | x] + E[||Y - Ybar||^2 | x]
   *   lossCFM            = lossFM          + crossTerm (= 0)                  + posteriorVar
   *
   * @param {number} x
   * @param {number} y
   * @param {number} t
   * @param {{x:number,y:number}|null} predU
   * @param {Array} [modes]
   * @param {'condot'|'vp'} [scheduleId='condot']
   */
  function evalVarianceDecomposition(x, y, t, predU, modes, scheduleId) {
    var field = evalMixtureField(x, y, t, modes, scheduleId, 0);
    var uBar = field.marginalU;
    var uPred =
      predU && typeof predU.x === 'number' && typeof predU.y === 'number'
        ? { x: predU.x, y: predU.y }
        : { x: uBar.x, y: uBar.y };

    var errX = uPred.x - uBar.x;
    var errY = uPred.y - uBar.y;
    var lossFM = errX * errX + errY * errY;

    var lossCFM = 0;
    var crossTerm = 0;
    var posteriorVar = 0;
    var perMode = [];

    for (var i = 0; i < field.components.length; i++) {
      var c = field.components[i];
      var w = c.posterior;
      var diffPredX = uPred.x - c.condU.x;
      var diffPredY = uPred.y - c.condU.y;
      var sqErr = diffPredX * diffPredX + diffPredY * diffPredY;

      var diffCondX = c.condU.x - uBar.x;
      var diffCondY = c.condU.y - uBar.y;
      var varTerm = diffCondX * diffCondX + diffCondY * diffCondY;

      lossCFM += w * sqErr;
      crossTerm += -2 * w * (errX * diffCondX + errY * diffCondY);
      posteriorVar += w * varTerm;

      perMode.push({
        id: c.id,
        label: c.label,
        color: c.color,
        posterior: w,
        sqErr: sqErr,
        weightedSqErr: w * sqErr,
        condU: c.condU
      });
    }

    return {
      x: x,
      y: y,
      t: field.t,
      scheduleId: field.scheduleId,
      predU: uPred,
      marginalU: uBar,
      lossCFM: lossCFM,
      lossFM: lossFM,
      crossTerm: crossTerm,
      posteriorVar: posteriorVar,
      identityResidual: Math.abs(lossCFM - (lossFM + crossTerm + posteriorVar)),
      fmPlusVarResidual: Math.abs(lossCFM - (lossFM + posteriorVar)),
      perMode: perMode,
      field: field
    };
  }

  /**
   * Sample a 2D vector field grid for background visualization in Screen 2 / Screen 3.
   */
  function sampleVectorFieldGrid(t, modes, scheduleId, gridOpts) {
    var opts = gridOpts || {};
    var cols = opts.cols || 13;
    var rows = opts.rows || 11;
    var xMin = opts.xMin !== undefined ? opts.xMin : -3.2;
    var xMax = opts.xMax !== undefined ? opts.xMax : 3.2;
    var yMin = opts.yMin !== undefined ? opts.yMin : -2.8;
    var yMax = opts.yMax !== undefined ? opts.yMax : 2.8;
    var modeStd = opts.modeStd || 0;

    var points = [];
    for (var r = 0; r < rows; r++) {
      var gy = rows === 1 ? (yMin + yMax) / 2 : yMin + (r / (rows - 1)) * (yMax - yMin);
      for (var c = 0; c < cols; c++) {
        var gx = cols === 1 ? (xMin + xMax) / 2 : xMin + (c / (cols - 1)) * (xMax - xMin);
        var f = evalMixtureField(gx, gy, t, modes, scheduleId, modeStd);
        var mag = Math.hypot(f.marginalU.x, f.marginalU.y);
        points.push({
          x: gx,
          y: gy,
          ux: f.marginalU.x,
          uy: f.marginalU.y,
          mag: mag,
          density: f.density
        });
      }
    }
    return points;
  }

  /* =========================================================================
   * 4. Exact ODE & SDE Samplers (§3.1 & §3.2, Screen 3)
   * ========================================================================= */

  /**
   * §3.1 Hand-calculated Euler toy ODE:
   *   dX/dt = -X, X_0 = 1, t in [0, 1]
   *   Exact: X_1 = exp(-1) = 0.367879...
   *   Euler: n=4 -> 0.3164, n=10 -> 0.3487, n=100 -> 0.3660.
   *
   * @param {number} [n=4]
   */
  function simulateToyEuler(n) {
    var steps = Math.max(1, Math.min(1000, Math.round(n || 4)));
    var h = 1 / steps;
    var exactFinal = Math.exp(-1);

    var points = [];
    var x = 1.0;
    for (var k = 0; k <= steps; k++) {
      var t = k * h;
      var ex = Math.exp(-t);
      points.push({
        step: k,
        t: t,
        eulerX: x,
        exactX: ex,
        error: x - ex,
        absError: Math.abs(x - ex)
      });
      if (k < steps) {
        // u_t(x) = -x
        x = x + h * (-x);
      }
    }

    var finalEuler = points[steps].eulerX;
    var absError = Math.abs(finalEuler - exactFinal);

    var exactCurve = [];
    for (var i = 0; i <= 100; i++) {
      var ti = i / 100;
      exactCurve.push({ t: ti, x: Math.exp(-ti) });
    }

    return {
      n: steps,
      h: h,
      finalEuler: finalEuler,
      exactFinal: exactFinal,
      absError: absError,
      relError: absError / exactFinal,
      points: points,
      exactCurve: exactCurve
    };
  }

  /**
   * 2D ODE (Euler) & SDE (Euler-Maruyama) particle transport simulator (§3.2).
   *
   * Uses a realistic finite mode width (modeStd = 0.25) so the exact mixture score
   * s_t(x) = nabla_x log p_t(x) stays finite and non-singular all the way to t = 1.
   * Diffusion schedule g_t = sigma_g * sqrt(v_t) (with sigma_g = 2.0 * sdeNoiseScale)
   * guarantees:
   *   - SDE + score correction ON: exact Fokker-Planck preservation of p_t(x) (same
   *     tight cluster variance v_1 = modeStd^2 as the ODE, stable across all NFE);
   *   - SDE + score correction OFF: uncompensated diffusion inflates final variance
   *     by factor (1 + sigma_g^2), visibly scattering the particle cloud away from modes!
   *
   * @param {object} [params]
   */
  function simulateParticles(params) {
    var cfg = params || {};
    var count = Math.max(8, Math.min(200, Math.round(cfg.count || 56)));
    var steps = Math.max(1, Math.min(128, Math.round(cfg.steps || 16)));
    var mode = cfg.mode === 'sde' || cfg.mode === 'both' ? cfg.mode : 'ode';
    var scheduleId = cfg.scheduleId === 'vp' ? 'vp' : 'condot';
    var sdeNoiseScale =
      typeof cfg.sdeNoiseScale === 'number' && isFinite(cfg.sdeNoiseScale)
        ? Math.max(0, cfg.sdeNoiseScale)
        : 1.0;
    var includeScoreCorrection =
      cfg.includeScoreCorrection !== undefined ? Boolean(cfg.includeScoreCorrection) : true;
    var modes = normalizeModes(cfg.modes);
    var seed = cfg.seed === undefined ? 42 : cfg.seed;
    var modeStd = typeof cfg.modeStd === 'number' && cfg.modeStd >= 0 ? cfg.modeStd : 0.25;
    var hitRadius = typeof cfg.hitRadius === 'number' && cfg.hitRadius > 0 ? cfg.hitRadius : 0.8;

    // Shared initial X_0 ~ N(0, I) drawn deterministically from seed
    var initRng = createRng(seed);
    var initParticles = new Array(count);
    for (var i = 0; i < count; i++) {
      initParticles[i] = { x: initRng.randn(), y: initRng.randn() };
    }

    // Separate deterministic noise stream for SDE Brownian increments
    var sdeNoiseRng = createRng((seed * 2654435761 + 1013904223) >>> 0);
    var sdeNoises = new Array(steps);
    for (var st = 0; st < steps; st++) {
      var stepArr = new Array(count);
      for (var pi = 0; pi < count; pi++) {
        stepArr[pi] = { ex: sdeNoiseRng.randn(), ey: sdeNoiseRng.randn() };
      }
      sdeNoises[st] = stepArr;
    }

    function runIntegrator(kind) {
      var h = 1 / steps;
      var sqrtH = Math.sqrt(h);
      var sigmaG = 2.0 * sdeNoiseScale;
      var particles = new Array(count);

      for (var p = 0; p < count; p++) {
        var cx = initParticles[p].x;
        var cy = initParticles[p].y;
        var path = new Array(steps + 1);
        path[0] = { step: 0, t: 0, x: cx, y: cy };

        for (var k = 0; k < steps; k++) {
          var tk = k * h;
          var field = evalMixtureField(cx, cy, tk, modes, scheduleId, modeStd);
          var driftX = field.marginalU.x;
          var driftY = field.marginalU.y;

          if (kind === 'sde') {
            var gt = sigmaG * Math.sqrt(field.variance);
            if (includeScoreCorrection && gt > 0) {
              var halfG2 = 0.5 * gt * gt;
              // Guard against explicit Euler overshoot ONLY for very coarse steps (e.g. n=2..4)
              // while leaving normal NFE (>= 8) 100% exact unmodified Euler-Maruyama.
              var odeContract = Math.abs(
                (field.alpha * field.alphaDot * modeStd * modeStd + field.beta * field.betaDot) /
                  field.variance
              ) * h;
              var scoreContract = (halfG2 * h) / field.variance;
              var maxAllowedScore = Math.max(0.15, 1.15 - odeContract);
              var safeScale = scoreContract > maxAllowedScore ? maxAllowedScore / scoreContract : 1.0;
              driftX += halfG2 * safeScale * field.marginalScore.x;
              driftY += halfG2 * safeScale * field.marginalScore.y;
            }
            var eps = sdeNoises[k][p];
            cx = cx + h * driftX + gt * sqrtH * eps.ex;
            cy = cy + h * driftY + gt * sqrtH * eps.ey;
          } else {
            cx = cx + h * driftX;
            cy = cy + h * driftY;
          }

          path[k + 1] = { step: k + 1, t: (k + 1) * h, x: cx, y: cy };
        }

        // Nearest target mode evaluation
        var bestDist = Infinity;
        var bestMode = modes[0];
        for (var m = 0; m < modes.length; m++) {
          var d = Math.hypot(cx - modes[m].x, cy - modes[m].y);
          if (d < bestDist) {
            bestDist = d;
            bestMode = modes[m];
          }
        }

        // Path curvature / straightness ratio: total arc length / chord length
        var arcLen = 0;
        for (var sIdx = 0; sIdx < steps; sIdx++) {
          arcLen += Math.hypot(
            path[sIdx + 1].x - path[sIdx].x,
            path[sIdx + 1].y - path[sIdx].y
          );
        }
        var chordLen = Math.hypot(cx - initParticles[p].x, cy - initParticles[p].y);

        particles[p] = {
          id: p,
          x0: initParticles[p].x,
          y0: initParticles[p].y,
          x1: cx,
          y1: cy,
          nearestModeId: bestMode.id,
          nearestModeColor: bestMode.color,
          distToNearestMode: bestDist,
          hitMode: bestDist <= hitRadius,
          straightnessRatio: chordLen > 1e-6 ? arcLen / chordLen : 1,
          path: path
        };
      }

      // Summary statistics
      var hitCount = 0;
      var sumDist = 0;
      var sumSqDist = 0;
      var sumStraight = 0;
      var modeCounts = {};
      for (var mc = 0; mc < modes.length; mc++) {
        modeCounts[modes[mc].id] = 0;
      }

      for (var q = 0; q < count; q++) {
        var pt = particles[q];
        if (pt.hitMode) hitCount++;
        sumDist += pt.distToNearestMode;
        sumSqDist += pt.distToNearestMode * pt.distToNearestMode;
        sumStraight += pt.straightnessRatio;
        modeCounts[pt.nearestModeId] = (modeCounts[pt.nearestModeId] || 0) + 1;
      }

      return {
        kind: kind,
        particles: particles,
        stats: {
          count: count,
          steps: steps,
          hitCount: hitCount,
          hitRate: hitCount / count,
          meanDistToMode: sumDist / count,
          rmsDistToMode: Math.sqrt(sumSqDist / count),
          meanStraightnessRatio: sumStraight / count,
          modeCounts: modeCounts
        }
      };
    }

    if (mode === 'both') {
      var odeRun = runIntegrator('ode');
      var sdeRun = runIntegrator('sde');
      return {
        mode: 'both',
        scheduleId: scheduleId,
        steps: steps,
        count: count,
        sdeNoiseScale: sdeNoiseScale,
        includeScoreCorrection: includeScoreCorrection,
        modes: modes,
        seed: seed,
        ode: odeRun,
        sde: sdeRun,
        // Convenience alias so callers reading .particles/.stats get ODE by default
        particles: odeRun.particles,
        stats: odeRun.stats
      };
    }

    var singleRun = runIntegrator(mode);
    return {
      mode: mode,
      scheduleId: scheduleId,
      steps: steps,
      count: count,
      sdeNoiseScale: sdeNoiseScale,
      includeScoreCorrection: includeScoreCorrection,
      modes: modes,
      seed: seed,
      ode: mode === 'ode' ? singleRun : null,
      sde: mode === 'sde' ? singleRun : null,
      particles: singleRun.particles,
      stats: singleRun.stats
    };
  }

  /* =========================================================================
   * 5. 1-Rectified Flow vs Reflow Comparison (§3.2, Screen 4)
   * ========================================================================= */

  /**
   * Exact analytical 1D bimodal 1-Rectified Flow velocity field:
   *   X_0 ~ N(0, 1) independent of Z ~ 0.5*N(-mu, sigma0^2) + 0.5*N(+mu, sigma0^2).
   *   X_t = (1 - t) * X_0 + t * Z.
   *   u_t^(1)(x) = E[Z - X_0 | X_t = x].
   *
   * Notable exact property at t = 0:
   *   u_0^(1)(x) = -x  =>  1-step Euler collapses EVERY particle to x = 0 (midpoint dead zone)!
   */
  function evalOneRFVelocity1D(x, t, mu, sigma0) {
    var tc = clamp(t, 0, 1);
    var v = (1 - tc) * (1 - tc) + tc * tc * sigma0 * sigma0;
    var cov = tc * sigma0 * sigma0 - (1 - tc);

    var dPos = x - tc * mu;
    var dNeg = x + tc * mu;

    // Log-posterior weights (equal prior 0.5 / 0.5)
    var lpPos = -0.5 * (dPos * dPos) / v;
    var lpNeg = -0.5 * (dNeg * dNeg) / v;
    var m = Math.max(lpPos, lpNeg);
    var ePos = Math.exp(lpPos - m);
    var eNeg = Math.exp(lpNeg - m);
    var wPos = ePos / (ePos + eNeg);
    var wNeg = eNeg / (ePos + eNeg);

    var uPos = mu + (cov / v) * dPos;
    var uNeg = -mu + (cov / v) * dNeg;
    return wPos * uPos + wNeg * uNeg;
  }

  /**
   * Integrate 1-RF ODE accurately using 4th-order Runge-Kutta to obtain the exact
   * deterministic Reflow coupling T(x0) and smooth ground-truth trajectory.
   */
  function integrateOneRFExact(x0, mu, sigma0, numSamples) {
    var n = numSamples || 64;
    var h = 1 / n;
    var x = x0;
    var traj = new Array(n + 1);
    traj[0] = { t: 0, x: x };

    for (var i = 0; i < n; i++) {
      var t = i * h;
      var k1 = evalOneRFVelocity1D(x, t, mu, sigma0);
      var k2 = evalOneRFVelocity1D(x + 0.5 * h * k1, t + 0.5 * h, mu, sigma0);
      var k3 = evalOneRFVelocity1D(x + 0.5 * h * k2, t + 0.5 * h, mu, sigma0);
      var k4 = evalOneRFVelocity1D(x + h * k3, t + h, mu, sigma0);
      x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
      traj[i + 1] = { t: (i + 1) * h, x: x };
    }

    return { finalX: x, trajectory: traj };
  }

  /**
   * Simulate 1-Rectified Flow (independent crossing coupling) vs Reflow (monotone
   * non-crossing model-generated coupling) at any NFE step count.
   *
   * @param {{ steps?: number, seed?: number, numCouplings?: number, numTestParticles?: number }} [params]
   */
  function simulateReflowComparison(params) {
    var cfg = params || {};
    var steps = Math.max(1, Math.min(64, Math.round(cfg.steps || 2)));
    var seed = cfg.seed === undefined ? 42 : cfg.seed;
    var numCouplings = Math.max(8, Math.min(48, Math.round(cfg.numCouplings || 22)));
    var numTest = Math.max(8, Math.min(40, Math.round(cfg.numTestParticles || 16)));

    var mu = 2.0;
    var sigma0 = 0.25;
    var hitRadius = 0.55;
    var rng = createRng(seed);

    // 1. Build dense monotone lookup table (x0_grid -> T(x0_grid)) for exact Reflow velocity field
    var gridSize = 121;
    var x0Grid = new Float64Array(gridSize);
    var z1Grid = new Float64Array(gridSize);
    for (var g = 0; g < gridSize; g++) {
      var xg = -3.2 + (g / (gridSize - 1)) * 6.4;
      x0Grid[g] = xg;
      z1Grid[g] = integrateOneRFExact(xg, mu, sigma0, 48).finalX;
    }

    // Because T(x0) is strictly monotone in x0, for any t in [0, 1],
    // x_t(x0) = (1 - t)*x0 + t*T(x0) is strictly increasing in x0!
    // Hence Reflow marginal velocity u_t^(2)(x) = T(x0*) - x0* is exact via binary search.
    function evalReflowVelocity1D(x, t) {
      var tc = clamp(t, 0, 1);
      var xMin = (1 - tc) * x0Grid[0] + tc * z1Grid[0];
      var xMax = (1 - tc) * x0Grid[gridSize - 1] + tc * z1Grid[gridSize - 1];
      if (x <= xMin) return z1Grid[0] - x0Grid[0];
      if (x >= xMax) return z1Grid[gridSize - 1] - x0Grid[gridSize - 1];

      var lo = 0;
      var hi = gridSize - 1;
      while (hi - lo > 1) {
        var mid = (lo + hi) >> 1;
        var xm = (1 - tc) * x0Grid[mid] + tc * z1Grid[mid];
        if (xm <= x) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      var xLo = (1 - tc) * x0Grid[lo] + tc * z1Grid[lo];
      var xHi = (1 - tc) * x0Grid[hi] + tc * z1Grid[hi];
      var frac = xHi === xLo ? 0 : (x - xLo) / (xHi - xLo);
      var x0Star = x0Grid[lo] * (1 - frac) + x0Grid[hi] * frac;
      var z1Star = z1Grid[lo] * (1 - frac) + z1Grid[hi] * frac;
      return z1Star - x0Star;
    }

    // 2. Sample independent couplings (1-RF) and monotone couplings (Reflow) for faint backdrop lines
    var oneRfCouplings = [];
    var reflowCouplings = [];
    for (var c = 0; c < numCouplings; c++) {
      // Stratified-ish spread across N(0, 1) with seeded jitter for visual clarity
      var cx0 = clamp(rng.randn(), -2.4, 2.4);
      var sign = rng.next() < 0.5 ? -1 : 1;
      var indepZ = sign * mu + sigma0 * rng.randn();
      var crossesMid = cx0 * indepZ < 0;
      oneRfCouplings.push({ x0: cx0, z1: indepZ, crossesMid: crossesMid });

      var reflowZ = integrateOneRFExact(cx0, mu, sigma0, 48).finalX;
      reflowCouplings.push({ x0: cx0, z1: reflowZ, crossesMid: cx0 * reflowZ < 0 });
    }

    // 3. Shared test starting points X_0 ~ N(0, 1) (symmetric & clear, avoiding x0 == 0 dead tie)
    var testX0 = [];
    for (var tp = 0; tp < numTest; tp++) {
      var val = clamp(rng.randn(), -2.2, 2.2);
      if (Math.abs(val) < 0.12) {
        val = (tp % 2 === 0 ? 1 : -1) * (0.25 + 0.15 * rng.next());
      }
      testX0.push(val);
    }
    testX0.sort(function (a, b) {
      return a - b;
    });

    var h = 1 / steps;

    function buildSide(isReflow) {
      var eulerTrajectories = [];
      var exactOdeTrajectories = [];
      var sumEndpointErr = 0;
      var maxEndpointErr = 0;
      var sumModeDist = 0;
      var hitCount = 0;
      var sumCurvature = 0;

      for (var i = 0; i < testX0.length; i++) {
        var x0 = testX0[i];
        var exactOne = integrateOneRFExact(x0, mu, sigma0, 32);
        var exactFinal = exactOne.finalX;

        // Exact ODE trajectory for this side
        var exactPts;
        if (!isReflow) {
          exactPts = exactOne.trajectory;
        } else {
          // Exact Reflow ODE trajectory is a straight line from x0 to T(x0)
          exactPts = [];
          for (var j = 0; j <= 32; j++) {
            var tj = j / 32;
            exactPts.push({ t: tj, x: (1 - tj) * x0 + tj * exactFinal });
          }
        }
        exactOdeTrajectories.push({ id: i, x0: x0, finalX: exactFinal, points: exactPts });

        // Compute Liu et al. straightness deviation S = int_0^1 (u_t(X_t) - (X_1 - X_0))^2 dt
        var chordSlope = exactFinal - x0;
        var straightDev = 0;
        for (var s = 0; s < exactPts.length - 1; s++) {
          var ptS = exactPts[s];
          var velS = isReflow
            ? evalReflowVelocity1D(ptS.x, ptS.t)
            : evalOneRFVelocity1D(ptS.x, ptS.t, mu, sigma0);
          var diffSlope = velS - chordSlope;
          straightDev += (diffSlope * diffSlope) / (exactPts.length - 1);
        }
        sumCurvature += straightDev;

        // Run N-step Euler integration
        var ex = x0;
        var eulerPts = [{ step: 0, t: 0, x: ex }];
        for (var k = 0; k < steps; k++) {
          var tk = k * h;
          var vel = isReflow
            ? evalReflowVelocity1D(ex, tk)
            : evalOneRFVelocity1D(ex, tk, mu, sigma0);
          ex = ex + h * vel;
          eulerPts.push({ step: k + 1, t: (k + 1) * h, x: ex });
        }

        var endpointError = Math.abs(ex - exactFinal);
        var distToMode = Math.min(Math.abs(ex - mu), Math.abs(ex + mu));
        var hit = distToMode <= hitRadius;

        sumEndpointErr += endpointError;
        if (endpointError > maxEndpointErr) maxEndpointErr = endpointError;
        sumModeDist += distToMode;
        if (hit) hitCount++;

        eulerTrajectories.push({
          id: i,
          x0: x0,
          eulerFinalX: ex,
          exactFinalX: exactFinal,
          endpointError: endpointError,
          distToTargetMode: distToMode,
          hitMode: hit,
          targetSign: exactFinal >= 0 ? 1 : -1,
          points: eulerPts
        });
      }

      var n = testX0.length;
      return {
        couplings: isReflow ? reflowCouplings : oneRfCouplings,
        exactOdeTrajectories: exactOdeTrajectories,
        eulerTrajectories: eulerTrajectories,
        metrics: {
          steps: steps,
          meanEndpointError: sumEndpointErr / n,
          maxEndpointError: maxEndpointErr,
          meanDistToTargetMode: sumModeDist / n,
          modeHitRate: hitCount / n,
          hitCount: hitCount,
          totalParticles: n,
          straightnessError: sumCurvature / n
        }
      };
    }

    return {
      steps: steps,
      seed: seed,
      xRange: [-3.2, 3.2],
      modes: [
        { id: 'upper', label: '目标模态 +2.0', center: mu, std: sigma0, color: '#2563eb' },
        { id: 'lower', label: '目标模态 −2.0', center: -mu, std: sigma0, color: '#d97706' }
      ],
      oneRF: buildSide(false),
      reflow: buildSide(true)
    };
  }

  /* =========================================================================
   * 6. 5-Step Paper Alignment Data (§4, Screen 4)
   * ========================================================================= */

  var PAPER_PROFILES = {
    condot: {
      id: 'condot',
      name: 'MIT 6.S184 (CondOT) / Rectified Flow',
      shortName: 'MIT CondOT',
      citation: 'Holderrieth & Erives (MIT 6.S184) / Liu et al. (ICLR 2023)',
      color: '#2563eb',
      timeDirection: '数据在 t = 1，纯噪声在 t = 0（从噪声流向数据）',
      dataEnd: 't = 1',
      noiseEnd: 't = 0',
      dataAtOne: true,
      alphaBetaExpr: 'xₜ = t·z + (1 − t)·ε，即 αₜ = t，βₜ = 1 − t',
      symbolPitfall: '课程用 z 表示数据、αₜ 乘数据、βₜ 乘噪声；与 SD3 的 t 方向恰好相反（t_MIT = 1 − t_SD3）。',
      predictionTarget: '速度场 uₜ(x) = z − ε（CondOT 下条件速度与时间无关）',
      targetConversion: 'u = z − ε；分数 s = −ε / (1 − t) = (t·u − xₜ) / (1 − t)',
      snrFormula: 'SNR(t) = t² / (1 − t)²，σ_eq = (1 − t) / t'
    },
    sd3: {
      id: 'sd3',
      name: 'SD3 / Flux（Rectified Flow 反向约定）',
      shortName: 'SD3 / Flux',
      citation: 'Esser et al. (ICML 2024, Scaling Rectified Flow Transformers)',
      color: '#7c3aed',
      timeDirection: '数据在 t = 0，纯噪声在 t = 1（沿用扩散论文习惯）',
      dataEnd: 't = 0',
      noiseEnd: 't = 1',
      dataAtOne: false,
      alphaBetaExpr: 'xₜ = (1 − t)·x₀ + t·ε，即 αₜ = 1 − t，βₜ = t',
      symbolPitfall: '同叫 Rectified Flow，但 t = 0 才是原图 x₀！速度方向为 ε − x₀，与 MIT 约定正好差一个负号。',
      predictionTarget: '反向速度 vₜ = ε − x₀（加噪方向速度，推理时从 t=1 往 t=0 退）',
      targetConversion: 'v = ε − x₀ = −u_MIT；去噪预测 x̂₀ = xₜ − t·vₜ',
      snrFormula: 'SNR(t) = (1 − t)² / t²，σ_eq = t / (1 − t)'
    },
    ddpm: {
      id: 'ddpm',
      name: 'DDPM（离散线性 VP 扩散）',
      shortName: 'DDPM',
      citation: 'Ho, Jain & Abbeel (NeurIPS 2020)',
      color: '#0f9d68',
      timeDirection: '数据在 n = 0，纯噪声在 n = 1000（离散时间步）',
      dataEnd: 'n = 0',
      noiseEnd: 'n = 1000',
      dataAtOne: false,
      alphaBetaExpr: 'xₙ = √ᾱₙ·x₀ + √(1 − ᾱₙ)·ε，即 α = √ᾱₙ，β = √(1 − ᾱₙ)',
      symbolPitfall: 'DDPM 原文的 βₙ 是单步加噪方差（1e-4→0.02），不是总噪声系数！总噪声系数是 √(1 − ᾱₙ)。',
      predictionTarget: '注入噪声 ε_θ(xₙ, n)（等价于按比例缩放的分数 −√(1 − ᾱₙ)·s）',
      targetConversion: 's = −ε / √(1 − ᾱₙ)；x̂₀ = (xₙ − √(1 − ᾱₙ)·ε) / √ᾱₙ',
      snrFormula: 'SNR(n) = ᾱₙ / (1 − ᾱₙ)，σ_eq = √((1 − ᾱₙ) / ᾱₙ)'
    },
    vpsde: {
      id: 'vpsde',
      name: 'VP SDE（连续保方差扩散）',
      shortName: 'VP SDE',
      citation: 'Song et al. (ICLR 2021, Score-Based SDE)',
      color: '#d97706',
      timeDirection: '数据在 t = 0，纯噪声在 t = 1（前向加噪 SDE）',
      dataEnd: 't = 0',
      noiseEnd: 't = 1',
      dataAtOne: false,
      alphaBetaExpr: 'αₜ = exp(−½∫₀ᵗ b(s)ds)，βₜ = √(1 − αₜ²)，b(t)=0.1+19.9t',
      symbolPitfall: 'Song 原文用 β(t) 表示 SDE 漂移率（笔记改记为 b(t)），极易与总噪声系数 βₜ 混淆！',
      predictionTarget: '边缘分数 s_θ(xₜ, t) ≈ ∇ₓ log pₜ(xₜ)',
      targetConversion: 'ε = −βₜ·s；概率流 ODE 速度 uₜ = cₜ·s + dₜ·xₜ',
      snrFormula: 'SNR(t) = αₜ² / (1 − αₜ²)，αₜ² + βₜ² ≡ 1（总方差守恒）'
    },
    edm: {
      id: 'edm',
      name: 'VE SDE / EDM（以噪声标准差 σ 为坐标）',
      shortName: 'VE / EDM',
      citation: 'Karras et al. (NeurIPS 2022, EDM)',
      color: '#dc2626',
      timeDirection: '数据在 σ = 0，纯噪声在 σ → ∞（直接以 σ_eq 当时间轴）',
      dataEnd: 'σ = 0',
      noiseEnd: 'σ = 80 (→ ∞)',
      dataAtOne: false,
      alphaBetaExpr: 'x_σ = x₀ + σ·ε，即 α ≡ 1，β = σ（数据不缩放，噪声不断叠加）',
      symbolPitfall: '输入 x 不做保方差缩放，所以任意方案除以 α 后 xₜ / αₜ = z + (βₜ/αₜ)ε 都直接化成 EDM！',
      predictionTarget: '去噪器 D_θ(x, σ) ≈ E[x₀ | x]（经预条件 c_skip, c_out 混合输出）',
      targetConversion: 's = (D_θ(x, σ) − x) / σ²；PF-ODE 满足 dx/dσ = (x − D_θ)/σ',
      snrFormula: 'SNR(σ) = 1 / σ²，σ 本身就是通用噪声坐标 σ_eq = β / α'
    }
  };

  /**
   * Build the 5-step paper alignment comparison matrix (§4) for any pair of papers at logSnr.
   * @param {'condot'|'sd3'|'ddpm'|'vpsde'|'edm'} idA
   * @param {'condot'|'sd3'|'ddpm'|'vpsde'|'edm'} idB
   * @param {number} [logSnr=0]
   */
  function comparePapers(idA, idB, logSnr) {
    var keyA = PAPER_PROFILES[idA] ? idA : 'condot';
    var keyB = PAPER_PROFILES[idB] ? idB : 'ddpm';
    var alignment = alignByLogSNR(logSnr === undefined ? 0 : logSnr);

    var profileA = PAPER_PROFILES[keyA];
    var profileB = PAPER_PROFILES[keyB];
    var alignedA = alignment.byId[keyA];
    var alignedB = alignment.byId[keyB];

    var scaleAtoB = alignedB.alpha / Math.max(alignedA.alpha, 1e-12);
    var scaleBtoA = alignedA.alpha / Math.max(alignedB.alpha, 1e-12);
    var sameDirection = profileA.dataAtOne === profileB.dataAtOne;

    var steps = [
      {
        step: 1,
        title: '先看时间方向',
        question: '数据在 t = 0 还是 t = 1？',
        valueA: profileA.timeDirection,
        valueB: profileB.timeDirection,
        note: sameDirection
          ? '两者数据所在端一致，时间前进方向相同。'
          : '注意时间方向相反！换算坐标时不能直接把 t 对 t 相等。'
      },
      {
        step: 2,
        title: '统一成 (αₜ, βₜ)',
        question: '换算成 xₜ = αₜ z + βₜ ε',
        valueA: profileA.alphaBetaExpr,
        valueB: profileB.alphaBetaExpr,
        note: '当前 log-SNR = ' + alignment.logSnr.toFixed(2) + ' 下，A: (α=' + alignedA.alpha.toFixed(3) + ', β=' + alignedA.beta.toFixed(3) + ')；B: (α=' + alignedB.alpha.toFixed(3) + ', β=' + alignedB.beta.toFixed(3) + ')。'
      },
      {
        step: 3,
        title: '核对字母归属',
        question: '防混淆：谁乘数据、谁乘噪声？',
        valueA: profileA.symbolPitfall,
        valueB: profileB.symbolPitfall,
        note: '读新论文先标出数据项与噪声项系数，避免被同名希腊字母误导。'
      },
      {
        step: 4,
        title: '确认预测目标',
        question: '输出 ε / z / 分数 / 速度如何线性互换？',
        valueA: profileA.predictionTarget + '（' + profileA.targetConversion + '）',
        valueB: profileB.predictionTarget + '（' + profileB.targetConversion + '）',
        note: '给定 xₜ 与 (αₜ, βₜ)，四种目标仅差线性变换；边缘场同样满足 uₜ = cₜ sₜ + dₜ x。'
      },
      {
        step: 5,
        title: '横向对比看 SNR',
        question: '先对齐 SNR = α²/β²，再按 α 比值缩放输入',
        valueA: alignedA.paramFormatted + '（σ_eq = ' + alignedA.sigmaEq.toFixed(3) + '，输入÷α = ×' + alignedA.inputScaleToVE.toFixed(3) + '）',
        valueB: alignedB.paramFormatted + '（σ_eq = ' + alignedB.sigmaEq.toFixed(3) + '，输入÷α = ×' + alignedB.inputScaleToVE.toFixed(3) + '）',
        note: '输入换算：x_B = (α_B / α_A)·x_A = ' + scaleAtoB.toFixed(4) + '·x_A（反向 ×' + scaleBtoA.toFixed(4) + '），二者严格等价于同一噪声水平 σ_eq = ' + alignment.sigmaEq.toFixed(3) + '。'
      }
    ];

    return {
      logSnr: alignment.logSnr,
      snr: alignment.snr,
      sigmaEq: alignment.sigmaEq,
      sameTimeDirection: sameDirection,
      inputScaleAtoB: scaleAtoB,
      inputScaleBtoA: scaleBtoA,
      paperA: {
        profile: profileA,
        aligned: alignedA
      },
      paperB: {
        profile: profileB,
        aligned: alignedB
      },
      steps: steps
    };
  }

  /* =========================================================================
   * Export API on window.DFMEngine (and globalThis / CommonJS for tests)
   * ========================================================================= */

  var DFMEngine = {
    version: '1.0.0',
    createRng: createRng,

    // 1. Schedule & SNR Unifier
    SCHEDULES: SCHEDULES,
    SCHEME_ORDER: SCHEME_ORDER,
    SNR_PRESETS: SNR_PRESETS,
    evalSchedule: evalSchedule,
    evalMitSchedule: evalMitSchedule,
    alignByLogSNR: alignByLogSNR,
    computeFourTargets: computeFourTargets,

    // 2. Forward Noising 3-View Simulator
    generateForwardViews: generateForwardViews,

    // 3. 2D Gaussian Mixture Marginal Velocity, Score & Variance Decomposition
    MODE_PRESETS: MODE_PRESETS,
    getModePreset: getModePreset,
    evalMixtureField: evalMixtureField,
    evalVarianceDecomposition: evalVarianceDecomposition,
    sampleVectorFieldGrid: sampleVectorFieldGrid,

    // 4. ODE & SDE Samplers
    simulateToyEuler: simulateToyEuler,
    simulateParticles: simulateParticles,

    // 5. 1-Rectified Flow vs Reflow
    simulateReflowComparison: simulateReflowComparison,

    // 6. 5-Step Paper Alignment
    PAPER_PROFILES: PAPER_PROFILES,
    comparePapers: comparePapers
  };

  if (typeof window !== 'undefined') {
    window.DFMEngine = DFMEngine;
  }
  if (root && typeof root === 'object') {
    root.DFMEngine = DFMEngine;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = DFMEngine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : typeof window !== 'undefined' ? window : this);
