// 스플랫의 투영 · 색 · 기울기 식. 한 벌만 적어 C++ (float · double) 과 OpenCL 이 같이 쓴다: splat_render.hpp 와 splat_opencl.cpp 가 SPLAT_MATH 를 저마다 정해 놓고 읽는다.
//   그래서 두 언어에 다 있는 것만 쓴다 (real · FN 은 부르는 쪽이 정한다, 전처리 줄 금지)
//   values: 스플랫 하나 = 자리 3 · 로그 크기 3 · 회전 wxyz 4 · logit 불투명도 1 · 색 계수 (기본색 rgb, r 나머지, g 나머지, b 나머지)
//   camera: 회전 9 (카메라 <- map, 행 우선) · 이동 3 · fx fy cx cy · 한 줄 읽는 동안의 움직임 (돎 3 · 옮김 3, 가운데 줄이 기준)
//   flat (화면에 놓인 스플랫): 자리 u v · Σ' 의 역행렬 (00 01 11) · 깊이 z · 불투명도 · 색 rgb
//   push (화면 쪽 기울기): u v · Σ' (00 01 11) · 불투명도 몫 · 색 rgb · z
SPLAT_MATH(
FN void splat_rotation(const real* q, real* r) {
  const real n = (real)1 / sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + (real)1e-20);
  const real w = q[0] * n; const real x = q[1] * n; const real y = q[2] * n; const real z = q[3] * n;
  r[0] = 1 - 2 * (y * y + z * z); r[1] = 2 * (x * y - z * w); r[2] = 2 * (x * z + y * w);
  r[3] = 2 * (x * y + z * w); r[4] = 1 - 2 * (x * x + z * z); r[5] = 2 * (y * z - x * w);
  r[6] = 2 * (x * z - y * w); r[7] = 2 * (y * z + x * w); r[8] = 1 - 2 * (x * x + y * y);
}

/* 롤링 셔터: 아래 줄일수록 늦게 읽혀 카메라가 그만큼 더 움직였다. 기울기에서는 이 고침을 상수로 본다 (한 장에 0.01 안쪽) */
FN void splat_in_camera(const real* v, const real* camera, real* y) {
  real x[3];
  for (int i = 0; i < 3; ++i) x[i] = camera[3 * i] * v[0] + camera[3 * i + 1] * v[1] + camera[3 * i + 2] * v[2] + camera[9 + i];
  const real most = (real)1.1 * camera[15];
  real row = x[2] > (real)0.1 ? camera[13] * x[1] / x[2] : 0;
  row = row > most ? most : row < -most ? -most : row;
  y[0] = x[0] + row * (camera[17] * x[2] - camera[18] * x[1] + camera[19]);
  y[1] = x[1] + row * (camera[18] * x[0] - camera[16] * x[2] + camera[20]);
  y[2] = x[2] + row * (camera[16] * x[1] - camera[17] * x[0] + camera[21]);
}

/* 야코비에 쓰는 x/z · y/z. 가운데가 화면 밖인 가까운 스플랫은 1 차 근사가 깨져 화면 전체를 덮는다: 화면 가장자리의 값으로 묶는다 (가운데 화소를 화면의 반으로 본다) */
FN void splat_slope(const real* camera, const real* y, real* t) {
  for (int i = 0; i < 2; ++i) {
    const real most = (real)1.1 * camera[14 + i] / camera[12 + i];
    const real slope = y[i] / y[2];
    t[i] = slope > most ? most : slope < -most ? -most : slope;
  }
}

/* a = (카메라 <- map) · 회전 · 크기, m = 투영의 야코비 · a : 화면의 Σ' = m mᵀ + 0.3.
   0.3 px² 은 3DGS 구현들의 관례다 (화소보다 작은 것이 사라지지 않게): 논문 식에는 없고, gsplat 문서의 eps2d 기본값 · Mip-Splatting (Yu 2024) 이 견준 넓이와 같다 */
FN void splat_axes(const real* v, const real* camera, const real* y, real* a, real* m) {
  real r[9]; real t[2]; 
  splat_rotation(v + 6, r);
  splat_slope(camera, y, t);
  for (int k = 0; k < 3; ++k) {
    const real s = exp(v[3 + k]);
    for (int i = 0; i < 3; ++i) a[3 * i + k] = (camera[3 * i] * r[k] + camera[3 * i + 1] * r[3 + k] + camera[3 * i + 2] * r[6 + k]) * s;
    m[k] = camera[12] / y[2] * (a[k] - t[0] * a[6 + k]);
    m[3 + k] = camera[13] / y[2] * (a[3 + k] - t[1] * a[6 + k]);
  }
}

/* 색을 뺀 flat 과 화면에서 닿는 반폭 (cut 시그마). 안 보이면 0 */
FN int splat_project(const real* v, const real* camera, real cut, real* flat, real* reach) {
  real y[3]; real a[9]; real m[6];
  splat_in_camera(v, camera, y);
  if (!(y[2] > (real)0.1)) return 0;
  splat_axes(v, camera, y, a, m);
  const real s00 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + (real)0.3;
  const real s01 = m[0] * m[3] + m[1] * m[4] + m[2] * m[5];
  const real s11 = m[3] * m[3] + m[4] * m[4] + m[5] * m[5] + (real)0.3;
  /* s00 · s11 − s01² 을 float 로 빼면 가까이서 길쭉한 것이 음수가 되어 α 가 무한대로 간다. 더하기만 하는 꼴로 */
  const real c0 = m[1] * m[5] - m[2] * m[4]; const real c1 = m[2] * m[3] - m[0] * m[5]; const real c2 = m[0] * m[4] - m[1] * m[3];
  const real det = c0 * c0 + c1 * c1 + c2 * c2 + (real)0.3 * (s00 + s11) - (real)0.09;
  if (!(det < (real)1e30)) return 0;
  flat[0] = camera[12] * y[0] / y[2] + camera[14];
  flat[1] = camera[13] * y[1] / y[2] + camera[15];
  flat[2] = s11 / det; flat[3] = -s01 / det; flat[4] = s00 / det;
  flat[5] = y[2];
  flat[6] = 1 / (1 + exp(-v[10]));
  reach[0] = cut * sqrt(s00); reach[1] = cut * sqrt(s11);
  return 1;
}

/* 카메라에서 스플랫 쪽 방향의 구면 조화 값, 1 차부터 (degree 까지) */
FN void splat_basis(const real* v, const real* camera, int degree, real* b) {
  real d[3];
  for (int i = 0; i < 3; ++i) d[i] = v[i] + camera[i] * camera[9] + camera[3 + i] * camera[10] + camera[6 + i] * camera[11];
  const real n = 1 / sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + (real)1e-20);
  const real x = d[0] * n; const real y = d[1] * n; const real z = d[2] * n;
  if (degree >= 1) { b[0] = (real)-0.4886025119 * y; b[1] = (real)0.4886025119 * z; b[2] = (real)-0.4886025119 * x; }
  if (degree >= 2) {
    b[3] = (real)1.0925484306 * x * y; b[4] = (real)-1.0925484306 * y * z; b[5] = (real)0.3153915653 * (3 * z * z - 1);
    b[6] = (real)-1.0925484306 * x * z; b[7] = (real)0.5462742153 * (x * x - y * y);
  }
  if (degree >= 3) {
    b[8] = (real)-0.5900435899 * y * (3 * x * x - y * y); b[9] = (real)2.8906114426 * x * y * z; b[10] = (real)-0.4570457995 * y * (5 * z * z - 1);
    b[11] = (real)0.3731763326 * z * (5 * z * z - 3); b[12] = (real)-0.4570457995 * x * (5 * z * z - 1); b[13] = (real)1.4453057213 * z * (x * x - y * y);
    b[14] = (real)-0.5900435899 * x * (x * x - 3 * y * y);
  }
}

/* full = 담고 있는 차수, degree = 지금 쓰는 차수 */
FN void splat_color(const real* v, const real* camera, int full, int degree, real* rgb) {
  real b[15];
  const int rest = (full + 1) * (full + 1) - 1; const int used = (degree + 1) * (degree + 1) - 1;
  splat_basis(v, camera, degree, b);
  for (int c = 0; c < 3; ++c) {
    real sum = (real)0.5 + (real)0.28209479177387814 * v[11 + c];
    for (int k = 0; k < used; ++k) sum += b[k] * v[14 + c * rest + k];
    rgb[c] = sum > 0 ? sum : 0;
  }
}

/* 화소에서의 α, e = Σ'⁻¹ (화소 − 자리) */
FN real splat_alpha(const real* flat, real px, real py, real cut2, real* e) {
  const real dx = px - flat[0]; const real dy = py - flat[1];
  e[0] = flat[2] * dx + flat[3] * dy; e[1] = flat[3] * dx + flat[4] * dy;
  real distance = dx * e[0] + dy * e[1];
  if (distance < 0) distance = 0;
  return distance > cut2 ? 0 : flat[6] * exp((real)-0.5 * distance);
}

/* 화소 하나의 몫을 push 에 더한다. t = 앞이 가리고 남은 빛, g = 그 화소의 rgb · 깊이합 · 덮음 기울기, left = 이 스플랫 뒤에 남은 g·(색 …) */
FN void splat_push(const real* flat, const real* e, real alpha, real t, const real* g, real left, real* push) {
  const real own = g[0] * flat[7] + g[1] * flat[8] + g[2] * flat[9] + g[3] * flat[5] + g[4];
  const real rest = 1 - alpha;
  const real k = alpha * (own * t - left / (rest > (real)1e-6 ? rest : (real)1e-6));
  push[0] += k * e[0]; push[1] += k * e[1];
  push[2] += (real)0.5 * k * e[0] * e[0]; push[3] += (real)0.5 * k * e[0] * e[1]; push[4] += (real)0.5 * k * e[1] * e[1];
  push[5] += k;
  for (int c = 0; c < 3; ++c) push[6 + c] += g[c] * alpha * t;
  push[9] += g[3] * alpha * t;
}

/* push → 값마다의 기울기 (자리 3 · 로그 크기 3 · 회전 4 · logit 1 · 색 계수). 보는 방향이 자리에 따라 바뀌는 항은 뺀다 */
FN void splat_chain(const real* v, const real* camera, int full, int degree, const real* push, real* grad) {
  real y[3]; real a[9]; real m[6]; real dm[6]; real h[9]; real dr[9]; real dy[3]; real b[15]; real j[4]; real t[2];
  splat_in_camera(v, camera, y);
  splat_axes(v, camera, y, a, m);
  for (int k = 0; k < 3; ++k) { dm[k] = 2 * (push[2] * m[k] + push[3] * m[3 + k]); dm[3 + k] = 2 * (push[3] * m[k] + push[4] * m[3 + k]); }
  const real iz = 1 / y[2]; const real fx = camera[12] * iz; const real fy = camera[13] * iz; const real tx = y[0] / y[2]; const real ty = y[1] / y[2];
  splat_slope(camera, y, t);
  for (int k = 0; k < 3; ++k) {
    const real s = exp(v[3 + k]); real sum = 0;
    const real c0 = fx * dm[k]; const real c1 = fy * dm[3 + k]; const real c2 = -fx * t[0] * dm[k] - fy * t[1] * dm[3 + k];
    for (int i = 0; i < 3; ++i) h[3 * i + k] = camera[i] * c0 + camera[3 + i] * c1 + camera[6 + i] * c2;
    sum = c0 * a[k] + c1 * a[3 + k] + c2 * a[6 + k];
    grad[3 + k] = sum;
    for (int i = 0; i < 3; ++i) dr[3 * i + k] = h[3 * i + k] * s;
  }
  const real n = 1 / sqrt(v[6] * v[6] + v[7] * v[7] + v[8] * v[8] + v[9] * v[9] + (real)1e-20);
  const real qw = v[6] * n; const real qx = v[7] * n; const real qy = v[8] * n; const real qz = v[9] * n;
  real dq[4];
  dq[0] = 2 * (-qz * dr[1] + qy * dr[2] + qz * dr[3] - qx * dr[5] - qy * dr[6] + qx * dr[7]);
  dq[1] = 2 * (qy * dr[1] + qz * dr[2] + qy * dr[3] - 2 * qx * dr[4] - qw * dr[5] + qz * dr[6] + qw * dr[7] - 2 * qx * dr[8]);
  dq[2] = 2 * (-2 * qy * dr[0] + qx * dr[1] + qw * dr[2] + qx * dr[3] + qz * dr[5] - qw * dr[6] + qz * dr[7] - 2 * qy * dr[8]);
  dq[3] = 2 * (-2 * qz * dr[0] - qw * dr[1] + qx * dr[2] + qw * dr[3] - 2 * qz * dr[4] + qy * dr[5] + qx * dr[6] + qy * dr[7]);
  const real along = dq[0] * qw + dq[1] * qx + dq[2] * qy + dq[3] * qz;
  grad[6] = (dq[0] - along * qw) * n; grad[7] = (dq[1] - along * qx) * n; grad[8] = (dq[2] - along * qy) * n; grad[9] = (dq[3] - along * qz) * n;
  j[0] = 0; j[1] = 0; j[2] = 0; j[3] = 0;
  for (int k = 0; k < 3; ++k) { j[0] += dm[k] * a[k]; j[1] += dm[k] * a[6 + k]; j[2] += dm[3 + k] * a[3 + k]; j[3] += dm[3 + k] * a[6 + k]; }
  const real in0 = fabs(tx) * camera[12] < (real)1.1 * camera[14] ? 1 : 0; const real in1 = fabs(ty) * camera[13] < (real)1.1 * camera[15] ? 1 : 0;
  dy[0] = fx * push[0] - in0 * fx * iz * j[1];
  dy[1] = fy * push[1] - in1 * fy * iz * j[3];
  dy[2] = -fx * tx * push[0] - fy * ty * push[1] + push[9] + iz * (-fx * j[0] + (1 + in0) * fx * t[0] * j[1] - fy * j[2] + (1 + in1) * fy * t[1] * j[3]);
  for (int i = 0; i < 3; ++i) grad[i] = camera[i] * dy[0] + camera[3 + i] * dy[1] + camera[6 + i] * dy[2];
  grad[10] = push[5] / (1 + exp(v[10]));
  const int rest = (full + 1) * (full + 1) - 1; const int used = (degree + 1) * (degree + 1) - 1;
  splat_basis(v, camera, degree, b);
  for (int c = 0; c < 3; ++c) {
    grad[11 + c] = (real)0.28209479177387814 * push[6 + c];
    for (int k = 0; k < rest; ++k) grad[14 + c * rest + k] = k < used ? b[k] * push[6 + c] : 0;
  }
}

/* 창 평균 (x · y · x² · y² · xy) 에서 SSIM 과 그 평균들에 대한 기울기 (d[0] = x 평균 · d[1] = x² 평균 · d[2] = xy 평균) */
FN real splat_ssim(real mx, real my, real xx, real yy, real xy, real* d) {
  const real c1 = (real)0.0001; const real c2 = (real)0.0009;
  const real a1 = 2 * mx * my + c1; const real a2 = 2 * (xy - mx * my) + c2;
  const real b1 = mx * mx + my * my + c1; const real b2 = xx - mx * mx + yy - my * my + c2;
  const real s = a1 * a2 / (b1 * b2);
  d[1] = -s / b2;
  d[2] = 2 * a1 / (b1 * b2);
  d[0] = 2 * my * a2 / (b1 * b2) - 2 * mx * s / b1 - 2 * mx * d[1] - my * d[2];
  return s;
}
)
