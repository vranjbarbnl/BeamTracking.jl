# Weak-strong beam-beam kick (BeamBeamParams; set up in ext/BeamTrackingBeamlinesExt/beambeam_bl.jl).
#
# Map, for one tracked ("weak") particle:
#   1. optional ideal closed crab of the weak beam:  x -> x - f(z)cos(alpha), y -> y - f(z)sin(alpha),
#      pz -> pz + f'(z)(px cos(alpha) + py sin(alpha)),  f(z) = amp*sin(k z)/k   (symplectic)
#   2. Hirata's boost to the head-on frame by the half crossing angle phi in the plane alpha
#      [K. Hirata, H. Moshammer, F. Ruggiero, Part. Accel. 40 (1993) 205; L.H.A. Leunissen et al.,
#      PRST-AB 3, 124002 (2000)]; same formulas as SixTrack/Xsuite (boost_hirata, inv_boost)
#   3. the 6D synchro-beam map: for each strong slice k (head first), at the collision point
#      S = (z - z_k)/2, the Bassetti-Erskine kick of a Gaussian slice whose sigmas follow the
#      strong beam's Twiss parameters (hourglass), with the energy change from the slice motion
#      and from the change of the slice size with S (Hirata's dpz = Fz + F.(p + F/2)/2)
#   4. the inverse boost and the inverse of 1.
# Every step works on plain floats, SIMD lanes (vifelse, fixed loop counts) and on GPUs (no
# allocation, no Float64 literal in Float32 code: constants are T(...) of the coordinate type).

# The Faddeeva function w(x + iy) = exp(-z^2) erfc(-iz) for x >= 0, y >= 0, by the algorithm of
# CERNLIB C335 (WWERF, K.S. Koelbig; W. Gautschi, SIAM J. Numer. Anal. 7 (1970) 187), as in
# MAD-X/SixTrack/Xsuite (cerrf). The two loops of the original are fused (the second one reads the
# R_n of the first in the same order) and run a fixed number of iterations, with the per-particle
# loop bounds as masks, so that SIMD lanes and GPU threads follow the same code. With the original
# constants (region 5.33 x 4.29, nc = 7 + 23q, nu = 10 + 21q, 9 continued-fraction terms outside)
# the relative error is up to 4e-10 (just outside the region and near the real axis). Since the
# fused loop costs the same for every particle, it uses a larger region and more terms: region
# 6.5 x 5.5, nc = 12 + 36q, nu = 49 everywhere: max relative error 3.4e-14 against
# SpecialFunctions' erfcx on a grid of [0, 14]^2 (checked in the tests).
# The scalar part of a TPS (for the piecewise-constant choices of the algorithm, whose
# derivatives are zero); floats, SIMD vectors and Duals are returned as they are.
@inline bb_scalar(x) = TPSAInterface.is_tps_type(typeof(x)) isa TPSAInterface.IsTPSType ? scalar(x) : x

@inline function bb_faddeeva(x, y, ::Type{T}) where {T}
  xlim = T(6.5)
  ylim = T(5.5)
  inreg = (y < ylim) & (x < xlim)
  xr = x/xlim
  arg = 1 - xr*xr
  q = (1 - y/ylim)*sqrt(vifelse(inreg, arg, one(arg)))
  q = vifelse(inreg, q, zero(q))
  qs = bb_scalar(q)
  nc = T(12) + floor(T(36)*qs)  # <= 48
  # The series starts at h^(1 - nc) = invh^(nc - 1) (the original pow(h, 1 - nc)) and is multiplied
  # by h only on the accumulating steps (starting from invh^48 underflowed near the region boundary,
  # q -> 0, and lost the series). Where even invh^(nc - 1) underflows (q below ~1e-4 in Float32,
  # ~1e-22 in Float64) the point is taken as outside the region: there the series reduces to the
  # continued fraction of the outside branch anyway
  lxl = (nc - 1)*log(vifelse(inreg, T(3.2)*q, one(q)))
  inreg = inreg & (bb_scalar(lxl) > T(0.9)*log(floatmin(T)))
  q = vifelse(inreg, q, zero(q))
  nc = vifelse(inreg, nc, zero(nc))
  invh = T(3.2)*q
  h = vifelse(inreg, 1/vifelse(inreg, invh, one(invh)), zero(q))
  half_invh = invh/2  # 1/(2h); 0 outside the region
  xl = exp(vifelse(inreg, lxl, zero(lxl)))
  Rx = zero(x)
  Ry = zero(x)
  Sx = zero(x)
  Sy = zero(x)
  for n in 49:-1:1
    nf = T(n)
    tx = y + half_invh + nf*Rx
    ty = x - nf*Ry
    tn = tx*tx + ty*ty
    nRx = tx/(2*tn)
    nRy = ty/(2*tn)
    Rx = nRx
    Ry = nRy
    acc = (nf <= nc)
    saux = Sx + xl
    nSx = Rx*saux - Ry*Sy
    nSy = Rx*Sy + Ry*saux
    Sx = vifelse(acc, nSx, Sx)
    Sy = vifelse(acc, nSy, Sy)
    xl = vifelse(acc, xl*h, xl)
  end
  a = T(1.12837916709551257390)  # 2/sqrt(pi)
  wx = vifelse(inreg, a*Sx, a*Rx)
  wy = vifelse(inreg, a*Sy, a*Ry)
  # On the real axis Re w = exp(-x^2) exactly (CERNLIB); only for plain numbers: for TPS and Duals
  # the comparison is on the scalar part and the branch would drop the y-derivatives
  if x isa Union{AbstractFloat,SIMD.Vec}
    wx = vifelse(y == zero(y), exp(-x*x), wx)
  end
  return wx, wy
end

# Normalized field (gx, gy) = -grad U of a 2D Gaussian charge with variances (sx2, sy2) at (x, y)
# (the field times 2 pi eps0/lambda: for a round beam g = r (1 - exp(-r^2/(2 sigma^2)))/r^2), and
# (Gx, Gy) = -dU/d(sx2), -dU/d(sy2), the derivatives of its potential with respect to the
# variances, which give the energy change from the hourglass effect. The Gaussian density obeys
# d rho/d(sx2) = (1/2) d^2 rho/dx^2, and so does U (normalized at infinity independently of the
# sizes): Gx = (1/2) d gx/dx, Gy = (1/2) d gy/dy, with d gx/dx + d gy/dy = exp(...)/(sx sy)
# (Poisson). d gx/dx comes from the Bassetti-Erskine formula with w'(z) = -2 z w(z) + 2i/sqrt(pi).
# Written for the larger variance first (swapped back after). A nearly round beam (relative
# difference of the variances below `rtol`) is evaluated as slightly flat, at that difference:
# relative error ~ rtol.
@inline function bb_field(x, y, sx2, sy2, ::Type{T}) where {T}
  rtol = T == Float32 ? T(1e-3) : T(3e-7)
  ax = abs(x)
  ay = abs(y)
  flip = sy2 > sx2
  u = vifelse(flip, ay, ax)
  w = vifelse(flip, ax, ay)
  su2 = vifelse(flip, sy2, sx2)
  sw2 = vifelse(flip, sx2, sy2)
  d = max(su2 - sw2, rtol*su2)
  su2 = sw2 + d
  su = sqrt(su2)
  sw = sqrt(sw2)
  sq = sqrt(2*d)
  w1x, w1y = bb_faddeeva(u/sq, w/sq, T)
  w2x, w2y = bb_faddeeva(u*(sw/su)/sq, w*(su/sw)/sq, T)
  ex = exp(-u*u/(2*su2) - w*w/(2*sw2))
  fac = T(1.77245385090551602730)/sq  # sqrt(pi)/sq
  gw = fac*(w1x - ex*w2x)  # E_w + i E_u = fac (w(z1) - ex w(z2))
  gu = fac*(w1y - ex*w2y)
  # d gu/du = Im d/du [fac (w(z1) - ex w(z2))], z1 = (u + i w)/sq, z2 = (u r + i w/r)/sq, r = sw/su
  r = sw/su
  a1 = u/sq
  b1 = w/sq
  a2 = a1*r
  b2 = b1/r
  two_over_sqrtpi = T(1.12837916709551257390)
  dgu = (fac/sq)*(-2*(a1*w1y + b1*w1x) + 2*ex*r*(a2*w2y + b2*w2x) + (u*sq/su2)*ex*w2y +
                  two_over_sqrtpi*(1 - ex*r))
  Gu = dgu/2
  Gw = (ex/(su*sw) - dgu)/2
  gx = vifelse(flip, gw, gu)
  gy = vifelse(flip, gu, gw)
  gx = vifelse(x < zero(x), -gx, gx)
  gy = vifelse(y < zero(y), -gy, gy)
  Gx = vifelse(flip, Gw, Gu)
  Gy = vifelse(flip, Gu, Gw)
  return gx, gy, Gx, Gy
end

"""
    beambeam_kick!(i, coords, boost, crab_weak, slices, hourglass, K)

Weak-strong beam-beam kick of a zero-length element (see the top of this file).

- `boost`: `(sin(phi), cos(phi), tan(phi), sin(alpha), cos(alpha))`, phi the half crossing angle,
  alpha the crossing plane
- `crab_weak`: `nothing` or `(amp, k)`, the ideal weak crab `f(z) = amp*sin(k z)/k`
- `slices`: tuple of `(z_k, x_k, y_k)` per strong slice, head first, in the head-on frame
- `hourglass`: `(ax0, ax1, ax2, ay0, ay1, ay2)`, the slice variances `sig_x^2(S) = ax0 + ax1 S + ax2 S^2`
- `K`: kick strength of one slice, `2 N_slice q_w q_s r_0/(beta_0 gamma_0) (1 + beta_w beta_s)/(beta_w + beta_s)`
"""
@inline function beambeam_kick!(i, coords::Coords, boost, crab_weak, slices, hourglass, K)
  @inbounds begin
    T = float_type(eltype(coords.v))
    v = coords.v
    sphi, cphi, tphi, salpha, calpha = boost
    ax0, ax1, ax2, ay0, ay1, ay2 = hourglass

    x = v[i,XI]
    px = v[i,PXI]
    y = v[i,YI]
    py = v[i,PYI]
    z = v[i,ZI]
    d = v[i,PZI]

    # 1. Ideal crab of the weak beam
    if !isnothing(crab_weak)
      amp, kw = crab_weak
      f = amp*z*sincu(kw*z)
      fp = amp*cos(kw*z)
      x = x - f*calpha
      y = y - f*salpha
      d = d + fp*(px*calpha + py*salpha)
    end

    # 2. Boost
    rel_p = 1 + d
    ps2 = rel_p*rel_p - px*px - py*py
    good = ps2 > zero(ps2)
    alive_at_start = (coords.state[i] == STATE_ALIVE)
    coords.state[i] = vifelse(!good & alive_at_start, STATE_LOST, coords.state[i])
    alive = (coords.state[i] == STATE_ALIVE)
    ps2 = vifelse(good, ps2, one(ps2))
    hh = rel_p - sqrt(ps2)
    pxs = px/cphi - hh*calpha*tphi/cphi
    pys = py/cphi - hh*salpha*tphi/cphi
    ds = d - px*calpha*tphi - py*salpha*tphi + hh*tphi*tphi
    pzs2 = (1 + ds)*(1 + ds) - pxs*pxs - pys*pys
    pzs2 = vifelse(pzs2 > zero(pzs2), pzs2, one(pzs2))
    pzs = sqrt(pzs2)
    hx = pxs/pzs
    hy = pys/pzs
    hs = 1 - (ds + 1)/pzs
    xs = (1 + hx*calpha*sphi)*x + (hx*salpha*sphi)*y + (calpha*tphi)*z
    ys = (hy*calpha*sphi)*x + (1 + hy*salpha*sphi)*y + (salpha*tphi)*z
    zs = (hs*calpha*sphi)*x + (hs*salpha*sphi)*y + z/cphi

    # 3. Synchro-beam map, one slice after the other (head of the strong bunch first)
    for k in 1:length(slices)
      zk, xk, yk = slices[k]
      S = (zs - zk)/2
      sx2 = ax0 + S*(ax1 + S*ax2)
      sy2 = ay0 + S*(ay1 + S*ay2)
      dsx2 = ax1 + 2*ax2*S
      dsy2 = ay1 + 2*ay2*S
      xb = xs + pxs*S - xk
      yb = ys + pys*S - yk
      gx, gy, Gx, Gy = bb_field(xb, yb, sx2, sy2, T)
      Fx = K*gx
      Fy = K*gy
      Fz = K*(Gx*dsx2 + Gy*dsy2)/2
      ds = ds + Fz + (Fx*(pxs + Fx/2) + Fy*(pys + Fy/2))/2
      xs = xs - S*Fx
      pxs = pxs + Fx
      ys = ys - S*Fy
      pys = pys + Fy
    end

    # 4. Inverse boost
    pzs2 = (1 + ds)*(1 + ds) - pxs*pxs - pys*pys
    good2 = pzs2 > zero(pzs2)
    coords.state[i] = vifelse(!good2 & alive, STATE_LOST, coords.state[i])
    alive = (coords.state[i] == STATE_ALIVE)
    pzs2 = vifelse(good2, pzs2, one(pzs2))
    pzs = sqrt(pzs2)
    hx = pxs/pzs
    hy = pys/pzs
    hs = 1 - (ds + 1)/pzs
    det = 1/cphi + (hx*calpha + hy*salpha - hs*sphi)*tphi
    l11 = (1/cphi + salpha*tphi*(hy - hs*salpha*sphi))/det
    l12 = (salpha*tphi*(hs*calpha*sphi - hx))/det
    l13 = -tphi*(calpha - hx*salpha*salpha*sphi + hy*calpha*salpha*sphi)/det
    l21 = (calpha*tphi*(-hy + hs*salpha*sphi))/det
    l22 = (1/cphi + calpha*tphi*(hx - hs*calpha*sphi))/det
    l23 = -tphi*(salpha - hy*calpha*calpha*sphi + hx*calpha*salpha*sphi)/det
    l31 = -hs*calpha*sphi/det
    l32 = -hs*salpha*sphi/det
    l33 = (1 + hx*calpha*sphi + hy*salpha*sphi)/det
    xn = l11*xs + l12*ys + l13*zs
    yn = l21*xs + l22*ys + l23*zs
    zn = l31*xs + l32*ys + l33*zs
    hh = (ds + 1 - pzs)*cphi*cphi
    pxn = pxs*cphi + hh*calpha*tphi
    pyn = pys*cphi + hh*salpha*tphi
    dn = ds + pxn*calpha*tphi + pyn*salpha*tphi - hh*tphi*tphi

    # Inverse of 1
    if !isnothing(crab_weak)
      f = amp*zn*sincu(kw*zn)
      fp = amp*cos(kw*zn)
      xn = xn + f*calpha
      yn = yn + f*salpha
      dn = dn - fp*(pxn*calpha + pyn*salpha)
    end

    v[i,XI] = vifelse(alive, xn, v[i,XI])
    v[i,PXI] = vifelse(alive, pxn, v[i,PXI])
    v[i,YI] = vifelse(alive, yn, v[i,YI])
    v[i,PYI] = vifelse(alive, pyn, v[i,PYI])
    v[i,ZI] = vifelse(alive, zn, v[i,ZI])
    v[i,PZI] = vifelse(alive, dn, v[i,PZI])
  end
end

# Longitudinal positions of the n equal-charge slices of a Gaussian bunch of RMS length sig_z,
# head (largest z) first. method 0: the centroid of each slice: slice k between the quantiles
# a_(k-1) and a_k is at n*sig_z*(phi(a_(k-1)) - phi(a_k)), phi the standard normal density (keeps
# the first moment of each slice). method 1: the median of each slice, sig_z*sqrt(2)*
# erfinv(2(k - 1/2)/n - 1), as Bmad's beambeam element (checked against Bmad). Host-side helper.
function beambeam_slice_centroids(n::Integer, sig_z, method::Integer=0)
  n >= 1 || error("BeamBeamParams: n_slice_strong must be >= 1, got $n")
  if method == 1
    return reverse([sig_z*sqrt(2)*erfinv(2*(k - 0.5)/n - 1) for k in 1:n])
  end
  method == 0 || error("BeamBeamParams: slice_method_strong must be 0 or 1, got $method")
  a = [k == 0 ? -Inf : k == n ? Inf : sqrt(2)*erfinv(2*k/n - 1) for k in 0:n]
  phi(t) = isinf(t) ? 0.0 : exp(-t^2/2)/sqrt(2pi)
  zc = [sig_z*n*(phi(a[k]) - phi(a[k+1])) for k in 1:n]
  return reverse(zc)
end
