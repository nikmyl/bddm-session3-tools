// OLS Regression Library for Session 3 Interactive Tools
// Vanilla JS — no dependencies. Handles n=300, p≤15.

// ============================================================
// Matrix Operations
// ============================================================

function matTranspose(A) {
  const m = A.length, n = A[0].length;
  const T = Array.from({length: n}, () => new Array(m));
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      T[j][i] = A[i][j];
  return T;
}

function matMultiply(A, B) {
  const m = A.length, n = B[0].length, p = B.length;
  const C = Array.from({length: m}, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      for (let k = 0; k < p; k++)
        C[i][j] += A[i][k] * B[k][j];
  return C;
}

function matInverse(M) {
  // Gauss-Jordan elimination for small matrices (≤15×15)
  const n = M.length;
  const aug = M.map((row, i) => {
    const r = row.slice();
    for (let j = 0; j < n; j++) r.push(i === j ? 1 : 0);
    return r;
  });
  for (let col = 0; col < n; col++) {
    // Partial pivoting
    let maxRow = col, maxVal = Math.abs(aug[col][col]);
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(aug[row][col]) > maxVal) {
        maxVal = Math.abs(aug[row][col]);
        maxRow = row;
      }
    }
    if (maxVal < 1e-12) return null; // Singular
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];
    const pivot = aug[col][col];
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= pivot;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = 0; j < 2 * n; j++) aug[row][j] -= factor * aug[col][j];
    }
  }
  return aug.map(row => row.slice(n));
}

// ============================================================
// Statistical Distribution Functions
// ============================================================

function logGamma(x) {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091,
            -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) ser += c[j] / ++y;
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

function betaFn(a, b) {
  return Math.exp(logGamma(a) + logGamma(b) - logGamma(a + b));
}

// Regularized incomplete beta function via Lentz continued fraction
function betacf(a, b, x) {
  const maxIter = 200, eps = 3e-12;
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < 1e-30) d = 1e-30;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    // Even step
    let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < 1e-30) d = 1e-30; d = 1 / d;
    c = 1 + aa / c; if (Math.abs(c) < 1e-30) c = 1e-30;
    h *= d * c;
    // Odd step
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < 1e-30) d = 1e-30; d = 1 / d;
    c = 1 + aa / c; if (Math.abs(c) < 1e-30) c = 1e-30;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

function betai(a, b, x) {
  // Regularized incomplete beta I_x(a,b)
  if (x < 0 || x > 1) return 0;
  if (x === 0 || x === 1) return x;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) +
                       a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2))
    return bt * betacf(a, b, x) / a;
  else
    return 1 - bt * betacf(b, a, 1 - x) / b;
}

// Two-tailed p-value from t-distribution
function tPValue(t, df) {
  const x = df / (df + t * t);
  return betai(df / 2, 0.5, x);
}

// P-value from F-distribution (upper tail)
function fPValue(f, df1, df2) {
  if (f <= 0) return 1;
  const x = df2 / (df2 + df1 * f);
  return betai(df2 / 2, df1 / 2, x);
}

// ============================================================
// OLS Regression
// ============================================================

function olsRegression(y, X, varNames) {
  // y: array of n values
  // X: n×p matrix (WITH intercept column already included)
  // varNames: array of p names (first should be "Intercept")
  const n = y.length, p = X[0].length;
  const Xt = matTranspose(X);
  const XtX = matMultiply(Xt, X);
  const XtXinv = matInverse(XtX);
  if (!XtXinv) return null; // Singular

  const yCol = y.map(v => [v]);
  const Xty = matMultiply(Xt, yCol);
  const bCol = matMultiply(XtXinv, Xty);
  const b = bCol.map(r => r[0]); // Coefficients

  // Fitted values and residuals
  const fitted = X.map(row => row.reduce((s, x, j) => s + x * b[j], 0));
  const residuals = y.map((yi, i) => yi - fitted[i]);

  // Sum of squares
  const yMean = y.reduce((s, v) => s + v, 0) / n;
  const SST = y.reduce((s, v) => s + (v - yMean) ** 2, 0);
  const SSR = residuals.reduce((s, v) => s + v * v, 0);
  const SSM = SST - SSR;

  const R2 = 1 - SSR / SST;
  const adjR2 = 1 - (SSR / (n - p)) / (SST / (n - 1));
  const MSR = SSR / (n - p);
  const MSM = SSM / (p - 1);
  const Fstat = MSM / MSR;
  const Fpval = fPValue(Fstat, p - 1, n - p);

  // Standard errors and t-stats
  const se = [];
  const tStats = [];
  const pValues = [];
  for (let j = 0; j < p; j++) {
    const seJ = Math.sqrt(MSR * XtXinv[j][j]);
    se.push(seJ);
    const tJ = b[j] / seJ;
    tStats.push(tJ);
    pValues.push(tPValue(tJ, n - p));
  }

  return {
    coefficients: b,
    se,
    tStats,
    pValues,
    R2,
    adjR2,
    Fstat,
    Fpval,
    n,
    p,
    residuals,
    fitted,
    varNames,
    SST, SSR, SSM
  };
}

// ============================================================
// Design Matrix Builder
// ============================================================

function buildDesignMatrix(data, predictorSpecs) {
  // predictorSpecs: array of {name, type, field, baseline?}
  // type: 'numeric' | 'dummy_set'
  // For dummy_set: field is the categorical column, baseline is the omitted category
  // Returns {X: matrix with intercept, varNames: names}
  const n = data.length;
  const varNames = ['Intercept'];
  const columns = [new Array(n).fill(1)]; // Intercept

  for (const spec of predictorSpecs) {
    if (spec.type === 'numeric') {
      varNames.push(spec.name);
      columns.push(data.map(d => d[spec.field]));
    } else if (spec.type === 'dummy_set') {
      const categories = [...new Set(data.map(d => d[spec.field]))].sort();
      const baseline = spec.baseline || categories[0];
      for (const cat of categories) {
        if (cat === baseline) continue;
        const dummyName = spec.name ? `${spec.name}_${cat}` : `is_${cat}`;
        varNames.push(dummyName);
        columns.push(data.map(d => d[spec.field] === cat ? 1 : 0));
      }
    } else if (spec.type === 'binary') {
      varNames.push(spec.name);
      columns.push(data.map(d => d[spec.field] ? 1 : 0));
    }
  }

  // Build X as row-major matrix
  const X = Array.from({length: n}, (_, i) => columns.map(col => col[i]));
  return {X, varNames};
}

// ============================================================
// VIF Computation
// ============================================================

function computeVIF(X, varNames) {
  // X includes intercept in column 0. Compute VIF for columns 1..p-1
  const n = X.length, p = X[0].length;
  const vifs = [];
  for (let j = 1; j < p; j++) {
    // Regress X_j on all other X columns (including intercept)
    const yj = X.map(row => row[j]);
    const Xj = X.map(row => row.filter((_, k) => k !== j));
    const auxNames = varNames.filter((_, k) => k !== j);
    const result = olsRegression(yj, Xj, auxNames);
    if (!result || result.R2 >= 1) {
      vifs.push({name: varNames[j], vif: Infinity, auxR2: 1});
    } else {
      vifs.push({name: varNames[j], vif: 1 / (1 - result.R2), auxR2: result.R2});
    }
  }
  return vifs;
}

// ============================================================
// Utilities
// ============================================================

function correlation(x, y) {
  const n = x.length;
  const mx = x.reduce((s, v) => s + v, 0) / n;
  const my = y.reduce((s, v) => s + v, 0) / n;
  let num = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = x[i] - mx, dy = y[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  return num / Math.sqrt(dx2 * dy2);
}

function descriptiveStats(arr) {
  const n = arr.length;
  const sorted = arr.slice().sort((a, b) => a - b);
  const sum = arr.reduce((s, v) => s + v, 0);
  const mean = sum / n;
  const variance = arr.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1);
  return {
    n, mean, sd: Math.sqrt(variance), min: sorted[0], max: sorted[n - 1],
    median: n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2
  };
}

function randomNormal(mu, sigma) {
  // Box-Muller transform
  const u1 = Math.random(), u2 = Math.random();
  return mu + sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Format p-value for display
function formatP(p) {
  if (p < 0.001) return '< 0.001';
  if (p < 0.01) return p.toFixed(3);
  return p.toFixed(3);
}

// Significance stars
function sigStars(p) {
  if (p < 0.001) return '***';
  if (p < 0.01) return '**';
  if (p < 0.05) return '*';
  if (p < 0.1) return '.';
  return '';
}
